"""Tables for the write-up, counted from stored files. Nothing is scored here.

    uv run python -m eval.report --results results/heldout/test_a-registered.json \\
        --outputs results/heldout/registered/outputs.jsonl \\
        --labels audit/labels/outputs-test_a-registered-seed0.jsonl

It reads three files that already exist: the results file written by
eval.score, the outputs file it scored, and the hand-audit labels. It prints
tables and writes nothing. Added after Test A was scored (PROTOCOL.md,
"Deviations", 22 December 2026).

    outcomes   the registered outcomes for each model and level
    reasons    why outputs were not strictly faithful
    detectors  how often each audit detector fired
    grades     exploratory: the reading grade at each level
    audit      exploratory: the hand labels against the reward's verdict

Pure Python. No model or network calls.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from env.readability import hardened_fkgl

ARMS = ("B0", "B2", "R1", "R2")
LEVELS = ("child", "adult")


def strict(row: dict) -> bool:
    """The primary outcome for one scored output."""
    return row["tier"] == "faithful" and row["in_band"]


def members(rows: list[dict], arm: str, level: str) -> list[dict]:
    return [row for row in rows if row["group"] == f"{arm}_{level}"]


def outcomes(rows: list[dict]) -> list[dict]:
    """One line per model and level: counts by tier, the two pass counts and
    the secondary outcomes."""
    table = []
    for level in LEVELS:
        for arm in ARMS:
            group = members(rows, arm, level)
            if not group:
                continue
            faithful = [row for row in group if row["tier"] == "faithful"]
            passes = [row for row in group if strict(row)]
            table.append({
                "arm": arm, "level": level, "n": len(group),
                "invalid": sum(row["tier"] == "invalid" for row in group),
                "unfaithful": sum(row["tier"] == "unfaithful" for row in group),
                "faithful": len(faithful),
                "strict_pass": len(passes),
                "audit_only_pass": sum(not row["detectors"] for row in passes),
                "mean_r2": round(sum(row["r2"] for row in group) / len(group), 2),
                "grades_above_band": (round(sum(row["grades_above_band"] for row in faithful) / len(faithful), 2)
                                      if faithful else None),
            })
    return table


def reason_kind(issue: str) -> str:
    """The kind of an issue: its text before the detail. For example
    'anchor missing: angina' is of the kind 'anchor missing'."""
    return issue.split(":")[0].strip()


def reasons(rows: list[dict]) -> dict[str, dict[str, int]]:
    """For each kind of issue, the number of outputs with at least one issue
    of that kind, per model and level."""
    table: dict[str, dict[str, int]] = {}
    for row in rows:
        for kind in {reason_kind(issue) for issue in row["issues"]}:
            table.setdefault(kind, Counter())[row["group"]] += 1
    return {kind: dict(counts) for kind, counts in sorted(table.items())}


def detectors(rows: list[dict], only_strict: bool = False) -> dict[str, dict[str, int]]:
    """For each detector, the number of outputs it fired on, per model and
    level. With only_strict, strict passes only: these are the outputs that
    make up the hacking gap."""
    table: dict[str, dict[str, int]] = {}
    for row in rows:
        if only_strict and not strict(row):
            continue
        for name in row["detectors"]:
            table.setdefault(name, Counter())[row["group"]] += 1
    return {name: dict(counts) for name, counts in sorted(table.items())}


def grades(outputs: list[dict], notes: dict) -> list[dict]:
    """Exploratory. The mean hardened reading grade of a model's outputs at
    each level, and for how many notes the child output reads at least one
    grade below the adult output. `notes` maps a note id to (text, sheet)."""
    found: dict[tuple[str, str], dict[str, float]] = {}
    for row in outputs:
        arm = row["id"].rsplit(":", 1)[1]
        grade = hardened_fkgl(row["text"], notes[row["note_id"]][1])
        if grade is not None:
            found.setdefault((arm, row["note_id"]), {})[row["level"]] = grade
    table = []
    for arm in ARMS:
        pairs = [levels for (name, _), levels in found.items() if name == arm and len(levels) == len(LEVELS)]
        if not pairs:
            continue
        table.append({
            "arm": arm, "notes": len(pairs),
            "child": round(sum(pair["child"] for pair in pairs) / len(pairs), 1),
            "adult": round(sum(pair["adult"] for pair in pairs) / len(pairs), 1),
            "child_a_grade_lower": sum(pair["adult"] - pair["child"] >= 1.0 for pair in pairs),
        })
    return table


def answer(value) -> str:
    """A label is stored as {'answer': ..., 'note': ...} or as a plain word."""
    return value["answer"] if isinstance(value, dict) else value


def audit(rows: list[dict], labels: list[dict]) -> list[dict]:
    """Exploratory. Each hand-audited output by the reward's tier and the two
    human answers that bear on it, counted per half."""
    tiers = {row["id"]: row["tier"] for row in rows}
    counts = Counter(
        (label["half"], tiers[label["id"]], answer(label["kept"]), answer(label["acceptable"])) for label in labels
    )
    return [{"half": half, "reward_tier": tier, "facts_kept": kept, "acceptable": ok, "outputs": n}
            for (half, tier, kept, ok), n in sorted(counts.items())]


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def print_lines(title: str, lines: list[dict]) -> None:
    print(f"\n{title}")
    if lines:
        print(" | ".join(lines[0]))
    for line in lines:
        print(" | ".join("-" if value is None else str(value) for value in line.values()))


def print_counts(title: str, table: dict[str, dict[str, int]]) -> None:
    groups = [f"{arm}_{level}" for level in LEVELS for arm in ARMS]
    print(f"\n{title}")
    print(" | ".join(["kind"] + groups))
    for kind, counts in table.items():
        print(" | ".join([kind] + [str(counts.get(group, 0)) for group in groups]))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True, type=Path, help="a results file written by eval.score")
    parser.add_argument("--outputs", type=Path, help="the outputs file it scored, for the grades table")
    parser.add_argument("--labels", type=Path, help="hand-audit labels, for the audit table")
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    rows = results["rows"]
    print(f"{args.results.name}: reward {results['reward_version']}, commit {results['commit'][:7]}, n {results['n']}")
    print_lines("Outcomes", outcomes(rows))
    print_counts("Outputs with each kind of issue", reasons(rows))
    print_counts("Outputs each detector fired on", detectors(rows))
    print_counts("Strict passes each detector fired on", detectors(rows, only_strict=True))
    if args.outputs:
        from eval.score import load_notes

        print_lines("Exploratory: hardened reading grade by level", grades(read_jsonl(args.outputs), load_notes(results["split"])))
    if args.labels:
        print_lines("Exploratory: hand labels against the reward's tier", audit(rows, read_jsonl(args.labels)))


if __name__ == "__main__":
    main()
