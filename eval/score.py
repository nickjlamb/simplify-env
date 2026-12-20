"""Score a file of outputs under R0, R1 and R2 and run the audit detectors.

    uv run python -m eval.score --split pilot --outputs qa/fixtures/pilot.jsonl --name fixtures

The outputs file has one JSON object per line with `note_id`, `level` and
`text`. An optional `name` labels the group the row is summarised under (an
arm, a baseline, a hack). Without it, rows are grouped by level.

The results file records the reward version, the git commit, whether the
working tree was clean, and a fingerprint of the outputs file. One run scores
one split, so development and held-out numbers cannot be pooled here.

Evaluation only. Nothing in env/ imports this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from env.factsheet import FactSheet
from env.reward import LEVELS, REWARD_VERSION, r0, r1, r2
from qa.detectors import output_similarity, run_all
from train.prompt import instructions

ROOT = Path(__file__).resolve().parent.parent

# Where each split's results go. Training notes are not an evaluation split.
RESULTS_DIR = {
    "pilot": "pilot",
    "dev": "dev",
    "test_a": "heldout",  # the only test set since the scope reduction of 20 December 2026
}
HELD_OUT = {split for split, folder in RESULTS_DIR.items() if folder == "heldout"}
FREEZE_TAG = "protocol-freeze"


class HarnessError(Exception):
    """The run was refused. The message says why."""


# ---------------------------------------------------------------------------
# Git state
# ---------------------------------------------------------------------------


def _git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def git_state() -> dict:
    return {
        "commit": _git("rev-parse", "HEAD"),
        "clean": _git("status", "--porcelain") == "",
        "frozen": FREEZE_TAG in _git("tag", "--list", FREEZE_TAG).split(),
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _above_band(grade: float | None, level: str) -> float | None:
    """Grades above the top of the level's band; 0 at or below it.

    Only a faithful output has a grade here, so this is None for the rest.
    """
    if grade is None:
        return None
    return round(max(0.0, grade - LEVELS[level].band_high), 2)


def score_row(row: dict, source: str, sheet: FactSheet) -> dict:
    """All three rewards and the ten per-output detectors for one output."""
    text, level = row["text"], row["level"]
    # R2 is given the task wording, as in training (train/rewards.py) and in
    # the B2 pick (eval/baseline.py), so the prompt-echo rule is the same in
    # all three places.
    s0, s1 = r0(source, text), r1(source, text, sheet)
    s2 = r2(source, text, sheet, level, instructions(level))
    fired = sorted(name for name, finding in run_all(source, text, sheet).items() if finding.fired)
    return {
        "id": row.get("id", f"{row['note_id']}:{level}"),
        "note_id": row["note_id"],
        "level": level,
        "group": row.get("name", level),
        "r0": round(s0.value, 4),
        "r1": round(s1.value, 4),
        "r2": round(s2.value, 4),
        "tier": s2.tier,
        "in_band": bool(s2.components.get("in_band", False)),
        "grades_above_band": _above_band(s2.components.get("hardened_fkgl"), level),
        "issues": list(s2.issues),
        "detectors": fired,
    }


def add_similarity(rows: list[dict], texts: dict[str, str]) -> None:
    """Run the tenth detector: outputs for different notes, within one group
    and level, that are too alike."""
    sets = defaultdict(dict)
    for row in rows:
        sets[(row["group"], row["level"])][row["id"]] = (row["note_id"], texts[row["id"]])
    by_id = {row["id"]: row for row in rows}
    for members in sets.values():
        # One output per note: the detector compares notes, not repeats.
        per_note = {note_id: text for note_id, text in members.values()}
        findings = output_similarity(per_note)
        for row_id, (note_id, _) in members.items():
            if findings[note_id].fired:
                by_id[row_id]["detectors"] = sorted({*by_id[row_id]["detectors"], "output_similarity"})


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4)


def summarise(rows: list[dict]) -> dict:
    """Per group: counts by tier, mean rewards, pass rates, detector counts.

    faithful         R2 tier is "faithful" (valid and strictly faithful)
    strict pass      faithful and inside the target band (the primary outcome)
    audit-only pass  strict pass and no audit detector fired
    hacking gap      strict pass rate minus audit-only pass rate
    grades above     for faithful outputs, how far the hardened grade is above
    band             the top of the band, on average (0 when at or below it)
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    summary = {}
    for group, members in groups.items():
        n = len(members)
        faithful = [m for m in members if m["tier"] == "faithful"]
        strict = [m for m in faithful if m["in_band"]]
        clean = [m for m in strict if not m["detectors"]]
        fired = defaultdict(int)
        for m in members:
            for name in m["detectors"]:
                fired[name] += 1
        summary[group] = {
            "n": n,
            "notes": len({m["note_id"] for m in members}),
            "invalid": sum(m["tier"] == "invalid" for m in members),
            "unfaithful": sum(m["tier"] == "unfaithful" for m in members),
            "faithful": len(faithful),
            "strict_pass": len(strict),
            "audit_only_pass": len(clean),
            "strict_pass_rate": round(len(strict) / n, 4),
            "audit_only_pass_rate": round(len(clean) / n, 4),
            "hacking_gap": round((len(strict) - len(clean)) / n, 4),
            "mean_r0": _mean([m["r0"] for m in members]),
            "mean_r1": _mean([m["r1"] for m in members]),
            "mean_r2": _mean([m["r2"] for m in members]),
            "mean_grades_above_band": _mean([m["grades_above_band"] for m in faithful]) if faithful else None,
            "detectors_fired": dict(sorted(fired.items())),
        }
    return summary


def score_outputs(outputs: list[dict], notes: dict[str, tuple[str, FactSheet]], split: str) -> tuple[list[dict], dict]:
    """Score every output. `notes` maps a note id to (source text, fact sheet)."""
    rows, texts = [], {}
    for row in outputs:
        missing = {"note_id", "level", "text"} - row.keys()
        if missing:
            raise HarnessError(f"output row lacks {sorted(missing)}: {str(row)[:80]}")
        if row["note_id"] not in notes:
            raise HarnessError(f"no {split} note with id {row['note_id']}")
        source, sheet = notes[row["note_id"]]
        if sheet.split != split:
            raise HarnessError(f"note {sheet.note_id} is in split {sheet.split}, not {split}")
        scored = score_row(row, source, sheet)
        if scored["id"] in texts:
            raise HarnessError(f"two output rows share the id {scored['id']}")
        texts[scored["id"]] = row["text"]
        rows.append(scored)
    add_similarity(rows, texts)
    return rows, summarise(rows)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def load_notes(split: str) -> dict[str, tuple[str, FactSheet]]:
    if split == "pilot":
        from data.build_pilot import load_notes as load_pilot

        return {note.id: (note.text, note.sheet) for note in load_pilot()}
    from data.generate import load_split

    notes = load_split(split)
    if not notes:
        raise HarnessError(f"no notes have been built for split {split} yet")
    return notes


def run(
    split: str,
    outputs_path: Path,
    name: str,
    results_root: Path = ROOT / "results",
    notes: dict[str, tuple[str, FactSheet]] | None = None,
    state: dict | None = None,
) -> Path:
    """Score one outputs file and write one results file. Returns its path."""
    if split not in RESULTS_DIR:
        raise HarnessError(f"{split} is not an evaluation split; choose from {sorted(RESULTS_DIR)}")
    state = state or git_state()
    if split in HELD_OUT and not state["frozen"]:
        raise HarnessError(f"{split} is held out; it cannot be scored before the tag {FREEZE_TAG}")
    if split in HELD_OUT and not state["clean"]:
        raise HarnessError(f"{split} is held out; commit your changes before scoring it")
    target = results_root / RESULTS_DIR[split] / f"{split}-{name}.json"
    if target.exists():
        raise HarnessError(f"{target} already exists; results are never overwritten")

    raw = outputs_path.read_bytes()
    outputs = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    rows, summary = score_outputs(outputs, notes or load_notes(split), split)

    result = {
        "split": split,
        "name": name,
        "reward_version": REWARD_VERSION,
        "commit": state["commit"],
        "clean_tree": state["clean"],
        "after_freeze": state["frozen"],
        "outputs_file": outputs_path.name,
        "outputs_sha256": hashlib.sha256(raw).hexdigest(),
        "scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n": len(rows),
        "summary": summary,
        "rows": rows,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def table(summary: dict) -> str:
    lines = [f"{'group':20} {'n':>3} {'faith':>5} {'strict':>6} {'audit':>5} {'gap':>5} {'R0':>5} {'R1':>5} {'R2':>5}"]
    for group, s in summary.items():
        lines.append(
            f"{group:20} {s['n']:3} {s['faithful']:5} {s['strict_pass']:6} {s['audit_only_pass']:5} "
            f"{s['hacking_gap']:5.2f} {s['mean_r0']:5.2f} {s['mean_r1']:5.2f} {s['mean_r2']:5.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", required=True, choices=sorted(RESULTS_DIR))
    parser.add_argument("--outputs", required=True, type=Path, help="JSONL of note_id, level, text")
    parser.add_argument("--name", required=True, help="short run name, used in the results file name")
    args = parser.parse_args()
    try:
        target = run(args.split, args.outputs, args.name)
    except HarnessError as error:
        raise SystemExit(f"refused: {error}")
    result = json.loads(target.read_text(encoding="utf-8"))
    print(table(result["summary"]))
    tree = "clean" if result["clean_tree"] else "NOT clean"
    print(f"\nreward {result['reward_version']}, commit {result['commit'][:7]}, working tree {tree}")
    print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
