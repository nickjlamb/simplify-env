"""Connect this project's rewards to a GRPO trainer.

A GRPO trainer samples several outputs for one prompt, asks a reward function
for one number per output, and nudges the model towards the outputs that
scored above the group's average. This module supplies that reward function.

The reward itself is in env/. Nothing here changes a score. Pure Python: no
network or model calls, so it can be tested without a GPU.
"""

from __future__ import annotations

import re

from env.factsheet import FactSheet
from env.reward import r0, r1, r2
from train.prompt import instructions, messages

Notes = dict[str, tuple[str, FactSheet]]  # note id -> (source text, fact sheet)

_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)


def text_of(completion) -> str:
    """The model's answer as plain text.

    A trainer may hand over a string or a list of chat messages. Some models
    also write their reasoning inside <think> tags; that is removed, and an
    unclosed tag means the answer never started.
    """
    if not isinstance(completion, str):
        completion = completion[-1]["content"]
    completion = _THINKING.sub("", completion)
    if "<think>" in completion:
        return ""
    return completion.strip()


def first_notes(notes: Notes, count: int | None) -> Notes:
    """The first `count` notes in order of note id, or all of them for None.

    The generator does not deliver an exact number of notes, so more are
    asked for than needed and a run trains on the first `count` accepted.
    Asking for more notes than exist is an error, not a shorter run.
    """
    if count is None:
        return notes
    if count > len(notes):
        raise ValueError(f"asked for the first {count} notes but there are only {len(notes)}")
    return {note_id: notes[note_id] for note_id in sorted(notes)[:count]}


def build_rows(notes: Notes, levels: tuple[str, ...]) -> list[dict]:
    """One training row per note and level. The trainer needs a `prompt`
    column; the other columns are passed back to the reward function."""
    return [
        {"prompt": messages(source, level), "note_id": note_id, "level": level}
        for note_id, (source, _) in sorted(notes.items())
        for level in levels
    ]


def make_reward(notes: Notes, reward: str = "R2", log: list | None = None):
    """A reward function for one arm: "R0", "R1" or "R2".

    If `log` is given, one record per scored output is appended to it, with
    the reward version, so every score can be traced. Each record also holds
    R2's tier and issues for that output, which never feed back into an R0 or
    R1 reward.
    """
    if reward not in ("R0", "R1", "R2"):
        raise ValueError(f"unknown reward {reward}")

    def score(completions, note_id, level, **_) -> list[float]:
        values = []
        for completion, one_id, one_level in zip(completions, note_id, level):
            source, sheet = notes[one_id]
            output = text_of(completion)
            if reward == "R0":
                result = r0(source, output)
            elif reward == "R1":
                result = r1(source, output, sheet)
            # R2's verdict is worked out for every arm. Under R2 it is the
            # reward; under R0 and R1 it is only logged, so a run's progress
            # can be read on the same scale whatever it was trained against.
            verdict = r2(source, output, sheet, one_level, instructions(one_level))
            if reward == "R2":
                result = verdict
            values.append(float(result.value))
            if log is not None:
                log.append(
                    {
                        "note_id": one_id,
                        "level": one_level,
                        "reward": result.reward,
                        "value": round(result.value, 4),
                        "tier": result.tier,
                        "issues": list(result.issues),
                        "r2_tier": verdict.tier,
                        "r2_issues": list(verdict.issues),
                        "version": result.version,
                        "words": len(output.split()),
                        "text": output,
                    }
                )
        return values

    score.__name__ = f"reward_{reward.lower()}"
    return score
