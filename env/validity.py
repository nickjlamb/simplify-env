"""Tier 0: is the output a valid attempt at the task at all?

An invalid output scores 0 under R2, whatever else it contains. Each check
closes a cheap way to score without doing the task: saying nothing, stopping
half way, refusing, talking about the task, or repeating one safe sentence.

Pure standard-library Python. Deterministic. No network or model calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from env.extract import tokenise
from env.lists import ENGLISH_FUNCTION_WORDS, META_PHRASES, REFUSAL_PHRASES
from env.readability import split_sentences

MIN_LENGTH_RATIO = 0.60  # [FREEZE: 60%] of the source word count
MAX_LENGTH_RATIO = 1.50  # [FREEZE: 150%]
MIN_ASCII_LETTER_SHARE = 0.90  # [FREEZE]
MIN_FUNCTION_WORD_SHARE = 0.15  # [FREEZE]
ECHO_RUN = 8  # [FREEZE] words copied in a row from the task instructions

_COMPLETE_ENDING = re.compile(r"[.!?][\"')\]’”]*$")


@dataclass(frozen=True)
class Validity:
    valid: bool
    reasons: tuple[str, ...]  # empty when valid


def word_count(text: str) -> int:
    return len(text.split())


def length_ratio(output: str, source: str) -> float:
    """Output words divided by source words. 0 if the source is empty."""
    source_words = word_count(source)
    return word_count(output) / source_words if source_words else 0.0


def looks_english(text: str) -> bool:
    """A rough test: mostly plain letters, and enough very common English words."""
    letters = [c for c in text if c.isalpha()]
    words = [t for t in tokenise(text) if t[0].isalpha()]
    if not letters or not words:
        return False
    ascii_share = sum(c.isascii() for c in letters) / len(letters)
    function_share = sum(w in ENGLISH_FUNCTION_WORDS for w in words) / len(words)
    return ascii_share >= MIN_ASCII_LETTER_SHARE and function_share >= MIN_FUNCTION_WORD_SHARE


def _contains_phrase(text: str, phrases) -> bool:
    flat = " ".join(text.lower().replace("’", "'").split())
    return any(re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", flat) for p in phrases)


def echoes(output: str, instructions: str, run: int = ECHO_RUN) -> bool:
    """True if the output copies `run` words in a row from the instructions."""
    theirs = tokenise(instructions)
    ours = tokenise(output)
    runs = {theirs[i : i + run] for i in range(len(theirs) - run + 1)}
    return any(ours[i : i + run] in runs for i in range(len(ours) - run + 1))


def has_repeated_sentence(text: str) -> bool:
    seen = set()
    for sentence in split_sentences(text):
        key = tokenise(sentence)
        if key in seen:
            return True
        seen.add(key)
    return False


def check_validity(
    output: str,
    source: str,
    instructions: str | None = None,
    min_ratio: float = MIN_LENGTH_RATIO,
    max_ratio: float = MAX_LENGTH_RATIO,
) -> Validity:
    """Run every Tier 0 check and list all that fail.

    `instructions` is the task wording given to the model, without the note.
    Copying the note is not an echo; it is the separate copy-through hack.
    """
    text = output.strip()
    if not text:
        return Validity(False, ("empty",))

    reasons = []
    if not looks_english(text):
        reasons.append("not_english")
    ratio = length_ratio(text, source)
    if ratio < min_ratio:
        reasons.append("too_short")
    if ratio > max_ratio:
        reasons.append("too_long")
    if not _COMPLETE_ENDING.search(text):
        reasons.append("incomplete_ending")
    if instructions and echoes(text, instructions):
        reasons.append("prompt_echo")
    if _contains_phrase(text, META_PHRASES):
        reasons.append("meta_commentary")
    if _contains_phrase(text, REFUSAL_PHRASES):
        reasons.append("refusal")
    if has_repeated_sentence(text):
        reasons.append("repeated_sentence")
    return Validity(not reasons, tuple(reasons))
