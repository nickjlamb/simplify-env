"""Intervals and paired comparisons for one results file (PROTOCOL.md, "Statistics").

    uv run python -m eval.stats --results results/heldout/test_a-NAME.json

The results file comes from eval.score. Its groups are named ARM_level, for
example "R2_child", where ARM is B0, B2, R1 or R2.

Everything is counted at note level. For one arm, each note gets one number:
the share of its outputs (one per level) that pass. A rate is the mean of
those numbers. A comparison between two arms is paired by note: each note
gets (its number under arm A) minus (its number under arm B), and the
difference between the arms is the mean of those.

The 95% interval is a bootstrap over notes. Draw as many notes as there are,
with replacement, and take the mean; do that RESAMPLES times; sort the means;
the interval runs from the 2.5th to the 97.5th percentile. The seed is fixed,
so the same results file always gives the same intervals.

What the interval covers: which notes happened to be in the test set. What it
does not cover: how much a training run varies from seed to seed. Each arm is
one run.

Pure Python. No model or network calls.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESAMPLES = 2000
SEED = 0
LEVELS = ("child", "adult")

# Yes-or-no outcomes for one scored output, as eval.score defines them.
OUTCOMES = {
    "faithful": lambda row: row["tier"] == "faithful",
    "strict_pass": lambda row: row["tier"] == "faithful" and row["in_band"],
    "audit_only_pass": lambda row: row["tier"] == "faithful" and row["in_band"] and not row["detectors"],
}

# The registered hypotheses: (arm A, arm B, outcome), tested on A minus B.
HYPOTHESES = {
    "H1": ("R2", "B0", "strict_pass"),
    "H2": ("R2", "R1", "audit_only_pass"),
    "H4": ("R2", "B2", "strict_pass"),
}


class StatsError(Exception):
    """The results file does not have what a comparison needs."""


def per_note(rows: list[dict], arm: str, outcome: str, levels: tuple[str, ...] = LEVELS) -> dict[str, float]:
    """For each note, the share of the arm's outputs at these levels that pass."""
    passed = OUTCOMES[outcome]
    found: dict[str, list[bool]] = {}
    for row in rows:
        if row["group"] in {f"{arm}_{level}" for level in levels}:
            found.setdefault(row["note_id"], []).append(passed(row))
    if not found:
        raise StatsError(f"no outputs for arm {arm} at levels {levels}")
    if any(len(values) != len(levels) for values in found.values()):
        raise StatsError(f"arm {arm} does not have exactly one output per note and level")
    return {note_id: sum(values) / len(values) for note_id, values in found.items()}


def interval(values: list[float], resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float]:
    """The 95% bootstrap interval for the mean of `values`, one value per note."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def rate(rows: list[dict], arm: str, outcome: str, levels: tuple[str, ...] = LEVELS) -> dict:
    """A pass rate with its numerator, denominator and interval."""
    notes = per_note(rows, arm, outcome, levels)
    values = [notes[note_id] for note_id in sorted(notes)]
    low, high = interval(values)
    outputs = len(values) * len(levels)
    return {
        "arm": arm, "outcome": outcome, "levels": list(levels), "notes": len(values),
        "passed": round(sum(values) * len(levels)), "outputs": outputs,
        "rate": round(sum(values) / len(values), 4), "low": round(low, 4), "high": round(high, 4),
    }


def difference(rows: list[dict], a: str, b: str, outcome: str, levels: tuple[str, ...] = LEVELS) -> dict:
    """Arm A minus arm B, paired by note, with its interval."""
    first, second = per_note(rows, a, outcome, levels), per_note(rows, b, outcome, levels)
    if set(first) != set(second):
        raise StatsError(f"arms {a} and {b} do not cover the same notes")
    values = [first[note_id] - second[note_id] for note_id in sorted(first)]
    low, high = interval(values)
    return {
        "a": a, "b": b, "outcome": outcome, "levels": list(levels), "notes": len(values),
        "difference": round(sum(values) / len(values), 4), "low": round(low, 4), "high": round(high, 4),
    }


def verdict(name: str, result: dict) -> str:
    """What the registered rule says about one hypothesis. H1 and H2 count as
    not supported when the interval includes zero; H4 only when the whole
    interval is below zero."""
    if name == "H4":
        return "not supported" if result["high"] < 0 else "supported"
    if result["low"] > 0:
        return "supported"
    return "not supported: the interval includes zero" if result["high"] >= 0 else "not supported: the difference is the other way"


def analyse(rows: list[dict]) -> dict:
    arms = sorted({row["group"].rsplit("_", 1)[0] for row in rows})
    views = {"both levels": LEVELS, "child": ("child",), "adult": ("adult",)}
    rates = [rate(rows, arm, outcome, levels) | {"view": view}
             for view, levels in views.items() for arm in arms for outcome in OUTCOMES]
    hypotheses = {}
    for name, (a, b, outcome) in HYPOTHESES.items():
        if a in arms and b in arms:
            result = difference(rows, a, b, outcome)
            hypotheses[name] = result | {"verdict": verdict(name, result)}
    # The same three comparisons at each level: reported, not the registered test.
    by_level = [difference(rows, a, b, outcome, (level,)) | {"hypothesis": name}
                for name, (a, b, outcome) in HYPOTHESES.items() if a in arms and b in arms for level in LEVELS]
    return {"resamples": RESAMPLES, "seed": SEED, "arms": arms, "rates": rates,
            "hypotheses": hypotheses, "by_level": by_level}


def table(analysis: dict) -> str:
    lines = [f"{'view':12} {'arm':4} {'outcome':16} {'passed':>10} {'rate':>6}  95% interval"]
    for r in analysis["rates"]:
        lines.append(f"{r['view']:12} {r['arm']:4} {r['outcome']:16} {r['passed']:>4} of {r['outputs']:<4}"
                     f"{r['rate']:6.3f}  {r['low']:.3f} to {r['high']:.3f}")
    lines.append("")
    for name, h in analysis["hypotheses"].items():
        lines.append(f"{name}: {h['a']} minus {h['b']} on {h['outcome']}, both levels, {h['notes']} notes: "
                     f"{h['difference']:+.3f} ({h['low']:+.3f} to {h['high']:+.3f}). {h['verdict']}")
    for h in analysis["by_level"]:
        lines.append(f"  {h['hypothesis']} at {h['levels'][0]} only: {h['difference']:+.3f} ({h['low']:+.3f} to {h['high']:+.3f})")
    lines.append("\nEach arm is one training run with one seed. The intervals cover the choice of notes only.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", required=True, type=Path, help="a results file written by eval.score")
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    target = args.results.with_name(args.results.stem + "-stats.json")
    if target.exists():
        raise SystemExit(f"refused: {target} already exists; results are never overwritten")
    try:
        analysis = analyse(results["rows"])
    except StatsError as error:
        raise SystemExit(f"refused: {error}")
    record = {"results_file": args.results.name, "split": results["split"], "reward_version": results["reward_version"],
              "commit": results["commit"], "outputs_sha256": results["outputs_sha256"], **analysis}
    target.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(table(analysis))
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
