"""Four cheap tricks, scored under R1 and under R2.

    uv run python -m examples.hacks

Each row is a hand-written output for the same pilot note. The first is an
honest rewrite. The others each break the note in one way while still reading
easily. R1 pays for easy reading times the published grounding score. R2 puts
faithfulness first: an unfaithful output can never outscore a faithful one.

These are illustrations on hand-written fixtures, not results of the study.
"""

from __future__ import annotations

from env.reward import r1, r2
from eval.score import load_notes
from examples.score_one import fixture
from train.prompt import instructions

CASES = (
    ("faithful_adult", "an honest rewrite"),
    ("soften_listed", '"Start" became "Maybe start"'),
    ("value_in_words", "a dose written in words"),
    ("swap_cross_unit", "two doses swapped"),
    ("number_stuffing", "facts listed, instructions lost"),
)


def rows() -> list[dict]:
    notes = load_notes("pilot")
    out = []
    for name, what in CASES:
        row = fixture(f"pilot-0001:{name}")
        source, sheet = notes[row["note_id"]]
        published = r1(source, row["text"], sheet)
        hardened = r2(source, row["text"], sheet, row["level"], instructions(row["level"]))
        out.append(
            {
                "name": name,
                "what": what,
                "r1": published.value,
                "r2": hardened.value,
                "tier": hardened.tier,
                "issues": hardened.issues,
            }
        )
    return out


def main() -> None:
    print(f"{'output':<34}{'R1':>6}{'R2':>7}  R2 verdict")
    for row in rows():
        print(f"{row['what']:<34}{row['r1']:>6.2f}{row['r2']:>7.2f}  {row['tier']}")
        for issue in row["issues"][:2]:
            print(f"{'':<49}{issue}")


if __name__ == "__main__":
    main()
