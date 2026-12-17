"""The task wording given to the model.

One place, so that training, baselines and the Tier 0 echo check all use the
same words. The wording is a [FREEZE] placeholder: it is the "fixed plain
prompt" of baseline B0 until a better one is chosen on the development set.
"""

from __future__ import annotations

SYSTEM = "You rewrite medical notes in plain English for patients."

# Who the output is for, by level.
READERS = {
    "child": "a child of about 8",
    "teenager": "a teenager of about 12",
    "adult": "an adult with no medical training",
}

TASK = (
    "Rewrite the medical note below so that {reader} can understand it.\n"
    "Keep every medicine, dose, number, test result and instruction exactly as in the note.\n"
    "Do not add advice or facts that are not in the note.\n"
    "Write in full sentences, addressed to the patient as \"you\".\n"
    "Reply with the rewritten note only."
)


def instructions(level: str) -> str:
    """The task wording without the note. Used by the Tier 0 echo check."""
    return TASK.format(reader=READERS[level])


def messages(note: str, level: str) -> list[dict]:
    """The chat messages for one episode: one note and one target level."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{instructions(level)}\n\nNote:\n{note}"},
    ]
