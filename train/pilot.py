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
        tiers = Counter(m["tier"] for m in members)
        issues = Counter(issue for m in members for issue in m["issues"])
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
