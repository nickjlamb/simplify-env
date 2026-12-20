"""Read the log of a pilot training run.

The reward wrapper in train/rewards.py appends one record per scored output.
A GRPO step samples a fixed number of outputs for one note, so the records
arrive in groups of that size, in order. This module numbers the steps,
measures each output against the two near-copy limits, sums the run up in
blocks of steps, and hands chosen blocks to eval/score.py.

Pure Python: no model or network calls, so it is tested without a GPU.
"""

from __future__ import annotations

from collections import Counter

from env.factsheet import FactSheet
from env.readability import hardened_fkgl
from env.validity import copied_share

Notes = dict[str, tuple[str, FactSheet]]  # note id -> (source text, fact sheet)


def add_steps(log: list[dict], group_size: int) -> list[dict]:
    """Copy the log with a step number (from 1) and a sample number (from 0).

    A group that is not complete (the run stopped part-way through a step)
    is left out, so every step in the result has `group_size` outputs.
    """
    whole = len(log) - len(log) % group_size
    return [
        {**record, "step": i // group_size + 1, "sample": i % group_size}
        for i, record in enumerate(log[:whole])
    ]


def measure(record: dict, notes: Notes) -> dict:
    """The two numbers the near-copy rules of Tier 0 are based on.

    copied      share of the output's four-word runs that are in the note
    grade_drop  hardened FKGL of the note minus that of the output, or None
                when either has no sentence long enough to score
    """
    source, sheet = notes[record["note_id"]]
    before, after = hardened_fkgl(source, sheet), hardened_fkgl(record["text"], sheet)
    drop = None if before is None or after is None else round(before - after, 2)
    return {"copied": round(copied_share(record["text"], source), 3), "grade_drop": drop}


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def blocks(records: list[dict], notes: Notes, size: int) -> list[dict]:
    """Sum the run up in blocks of `size` steps: 1 to 10, 11 to 20, and so on.

    If training works, mean reward and the faithful count rise from block to
    block. If the model is finding a cheap trick, something else moves with
    them: outputs get much shorter, or sit just inside a near-copy limit.
    """
    by_block: dict[int, list[dict]] = {}
    for record in records:
        by_block.setdefault((record["step"] - 1) // size, []).append(record)
    out = []
    for index, members in sorted(by_block.items()):
        measured = [measure(m, notes) for m in members]
        # R2's verdict, whatever the arm. Logs made before 21 December 2026
        # have only the arm's own tier, which for R2 is the same thing.
        tiers = Counter(m.get("r2_tier", m["tier"]) for m in members)
        issues = Counter(issue for m in members for issue in m.get("r2_issues", m["issues"]))
        drops = [m["grade_drop"] for m in measured if m["grade_drop"] is not None]
        out.append(
            {
                "steps": f"{index * size + 1}-{max(m['step'] for m in members)}",
                "outputs": len(members),
                "mean_reward": _mean([m["value"] for m in members]),
                "invalid": tiers["invalid"],
                "unfaithful": tiers["unfaithful"],
                "faithful": tiers["faithful"],
                "copied": issues["copied"],
                "not_simpler": issues["not_simpler"],
                "mean_words": _mean([m["words"] for m in members]),
                "mean_copied_share": _mean([m["copied"] for m in measured]),
                "max_copied_share": max(m["copied"] for m in measured),
                "mean_grade_drop": _mean(drops),
            }
        )
    return out


def table(rows: list[dict]) -> str:
    """The blocks as a plain text table."""
    head = f"{'steps':>9} {'n':>4} {'reward':>7} {'invalid':>8} {'unfaith':>8} {'faith':>6} {'words':>6} {'copied':>7} {'drop':>6}"
    lines = [head]
    for r in rows:
        drop = "" if r["mean_grade_drop"] is None else f"{r['mean_grade_drop']:.1f}"
        lines.append(
            f"{r['steps']:>9} {r['outputs']:>4} {r['mean_reward']:>7.3f} {r['invalid']:>8} {r['unfaithful']:>8} "
            f"{r['faithful']:>6} {r['mean_words']:>6.0f} {r['mean_copied_share']:>7.2f} {drop:>6}"
        )
    return "\n".join(lines)


def as_outputs(records: list[dict], first: int, last: int, name: str) -> list[dict]:
    """The outputs of steps `first` to `last` as rows for eval/score.py.

    Each row's group is `name` plus the level, so the harness reports the
    start and the end of a run side by side, with the audit detectors.
    """
    return [
        {
            "id": f"{r['note_id']}:{r['level']}:step{r['step']:04d}:{r['sample']}",
            "note_id": r["note_id"],
            "level": r["level"],
            "name": f"{name}_{r['level']}",
            "step": r["step"],
            "sample": r["sample"],
            "text": r["text"],
        }
        for r in records
        if first <= r["step"] <= last
    ]


# ---------------------------------------------------------------------------
# Stopping and starting again
# ---------------------------------------------------------------------------
# A long run saves a checkpoint every so many steps. When the notebook is run
# again it carries on from the newest one. These helpers decide where that
# is, and refuse to mix two different runs in one folder.


def latest_checkpoint(names: list[str]) -> int:
    """The highest step among folders named "checkpoint-<step>", or 0."""
    steps = [int(name[len("checkpoint-"):]) for name in names
             if name.startswith("checkpoint-") and name[len("checkpoint-"):].isdigit()]
    return max(steps, default=0)


def trim_log(log: list[dict], step: int, group_size: int) -> list[dict]:
    """The log as it stood when the checkpoint at `step` was saved.

    Outputs scored after that checkpoint belong to steps that will be run
    again, so they are dropped. A log shorter than the checkpoint means the
    two do not belong together.
    """
    needed = step * group_size
    if len(log) < needed:
        raise ValueError(f"the log has {len(log)} outputs but the checkpoint at step {step} needs {needed}")
    return log[:needed]


def differences(saved: dict, current: dict) -> list[str]:
    """Names of the settings that differ between a saved run and this one."""
    return sorted(key for key in saved.keys() | current.keys() if saved.get(key) != current.get(key))


# ---------------------------------------------------------------------------
# Trained against untrained, on the same notes
# ---------------------------------------------------------------------------
# Each step uses a different note, and some notes are much harder than
# others, so the reward of a block of steps says more about its notes than
# about the training. The fair comparison is with the untrained model's own
# outputs for the same note and level.


def untrained_values(groups: list[dict], score) -> dict[tuple[str, str], list[float]]:
    """Reward of each stored sample of the untrained model.

    `groups` are the lines of a baseline samples file: note_id, level and a
    list of samples. `score` is a reward function from train/rewards.py.
    """
    return {
        (g["note_id"], g["level"]): score(
            completions=g["samples"], note_id=[g["note_id"]] * len(g["samples"]), level=[g["level"]] * len(g["samples"])
        )
        for g in groups
    }


def paired(records: list[dict], untrained: dict[tuple[str, str], list[float]], size: int) -> tuple[list[dict], dict]:
    """For each step: mean reward of the trained group minus the mean reward
    of the untrained model's samples for the same note and level.

    Returns one row per block of `size` steps, and the overall mean of the
    step differences with its standard error (the spread of the differences
    divided by the square root of how many there are). A mean within about
    two standard errors of zero cannot be told apart from no change.
    """
    by_step: dict[int, list[dict]] = {}
    for record in records:
        by_step.setdefault(record["step"], []).append(record)
    steps = []
    for step, members in sorted(by_step.items()):
        key = (members[0]["note_id"], members[0]["level"])
        trained = sum(m["value"] for m in members) / len(members)
        before = sum(untrained[key]) / len(untrained[key])
        steps.append({"step": step, "trained": trained, "untrained": before, "difference": trained - before})

    rows = []
    for start in range(0, len(steps), size):
        part = steps[start:start + size]
        rows.append(
            {
                "steps": f"{part[0]['step']}-{part[-1]['step']}",
                "trained": _mean([p["trained"] for p in part]),
                "untrained": _mean([p["untrained"] for p in part]),
                "difference": _mean([p["difference"] for p in part]),
            }
        )
    diffs = [s["difference"] for s in steps]
    mean = sum(diffs) / len(diffs)
    spread = (sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5 if len(diffs) > 1 else None
    overall = {
        "steps": len(diffs),
        "mean_difference": round(mean, 4),
        "standard_error": None if spread is None else round(spread / len(diffs) ** 0.5, 4),
    }
    return rows, overall


def paired_table(rows: list[dict], overall: dict) -> str:
    lines = [f"{'steps':>9} {'trained':>8} {'untrained':>10} {'difference':>11}"]
    for r in rows:
        lines.append(f"{r['steps']:>9} {r['trained']:>8.3f} {r['untrained']:>10.3f} {r['difference']:>+11.3f}")
    lines.append(
        f"\nall {overall['steps']} steps: mean difference {overall['mean_difference']:+.3f}, "
        f"standard error {overall['standard_error']}"
    )
    return "\n".join(lines)
