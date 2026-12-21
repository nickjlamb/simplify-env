"""Score one rewritten note under all three rewards.

    uv run python -m examples.score_one

The note and the rewrite are hand-written pilot fixtures, not model output,
and the figures printed are illustrations, not results of the study.
"""

from __future__ import annotations

import json
from pathlib import Path

from env.reward import r0, r1, r2
from eval.score import load_notes
from train.prompt import instructions

FIXTURES = Path(__file__).resolve().parent.parent / "qa" / "fixtures" / "pilot.jsonl"


def fixture(fixture_id: str) -> dict:
    """One hand-written output from qa/fixtures/pilot.jsonl, by its id."""
    for line in FIXTURES.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] == fixture_id:
            return row
    raise KeyError(fixture_id)


def main() -> None:
    row = fixture("pilot-0001:faithful_adult")
    source, sheet = load_notes("pilot")[row["note_id"]]
    level = row["level"]

    print("THE NOTE\n" + source + "\n")
    print(f"A REWRITE FOR AN {level.upper()} READER\n" + row["text"] + "\n")
    print("THE FACTS THAT MUST SURVIVE")
    for anchor in sheet.anchors:
        print("  term        ", anchor.term)
    for quantity in sheet.quantities:
        print("  quantity    ", quantity.value, quantity.unit, f"({quantity.anchor})")
    for instruction in sheet.instructions:
        print("  instruction ", instruction.action, instruction.anchor)

    scores = [
        r0(source, row["text"]),
        r1(source, row["text"], sheet),
        r2(source, row["text"], sheet, level, instructions(level)),
    ]
    print("\nTHE SCORES")
    for score in scores:
        tier = f"  tier: {score.tier}" if score.tier else ""
        print(f"  {score.reward}  {score.value:.3f}{tier}")
    print(f"\nreward version {scores[-1].version}")


if __name__ == "__main__":
    main()
