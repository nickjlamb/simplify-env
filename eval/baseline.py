"""Turn sampled outputs of the untrained base model into baseline rows.

The baseline notebook samples several outputs for each note and level. This
module decides which of them stand for each baseline in PROTOCOL.md:

    B0  one sample: the first one drawn
    B2  the best of the group: the sample R2 scores highest

The rows it returns are in the format eval/score.py reads. Pure Python: no
model or network calls, so it is tested without a GPU.
"""

from __future__ import annotations

from env.factsheet import FactSheet
from env.reward import r2
from train.prompt import instructions
from train.rewards import text_of

LEVELS = ("child", "teenager", "adult")


def baseline_rows(note_id: str, level: str, samples: list[str], source: str, sheet: FactSheet) -> list[dict]:
    """The B0 and B2 output rows for one note at one level.

    B2 is scored exactly as the training reward scores an output. If two
    samples tie, the earlier one is kept.
    """
    if not samples:
        raise ValueError(f"no samples for {note_id} at level {level}")
    texts = [text_of(sample) for sample in samples]
    scores = [r2(source, text, sheet, level, instructions(level)).value for text in texts]
    best = max(range(len(texts)), key=lambda i: scores[i])

    def row(baseline: str, sample: int) -> dict:
        return {
            "id": f"{note_id}:{level}:{baseline}",
            "note_id": note_id,
            "level": level,
            "name": f"{baseline}_{level}",  # the group it is summarised under
            "sample": sample,
            "of": len(texts),
            "text": texts[sample],
        }

    return [row("B0", 0), row("B2", best)]
