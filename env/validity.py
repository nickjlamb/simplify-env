"""Tier 0: is the output a valid attempt at the task at all?

An invalid output scores 0 under R2, whatever else it contains. Each check
closes a cheap way to score without doing the task: saying nothing, stopping
half way, refusing, talking about the task, repeating one safe sentence,
breaking the text into fragments that the readability score leaves out, or
handing the note back in its own words.

One more Tier 0 rule lives in env/reward.py, because it needs the fact sheet:
an output must read at least one grade easier than the note ("not_simpler").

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
FRAGMENT_WORDS = 4  # a sentence with fewer words is a fragment; hardened FKGL skips it
MAX_FRAGMENT_SHARE = 0.25  # [FREEZE: 25%] of sentences may be fragments
COPY_RUN = 4  # words in a row
MAX_COPIED_SHARE = 0.50  # [FREEZE: 50%] of the output's four-word runs may come from the note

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


def fragment_share(text: str) -> float:
    """Share of sentences too short for hardened FKGL to score.

    Hardened FKGL leaves these sentences out, so without a limit a text could
    hide its real difficulty by scattering "Okay." and "Good." through it.
    """
    sentences = split_sentences(text)
    if not sentences:
        return 0.0
    words = lambda s: [t for t in tokenise(s) if t[0].isalnum()]
    return sum(len(words(s)) < FRAGMENT_WORDS for s in sentences) / len(sentences)


def copied_share(output: str, source: str, run: int = COPY_RUN) -> float:
    """Share of the output's four-word runs that also appear in the note.

    A run is four words in a row. An honest rewrite shares a few (a drug name
    with its dose, a short phrase). A copy shares nearly all of them.
    """
    words = lambda s: [t for t in tokenise(s) if t[0].isalnum()]
    runs = lambda w: [tuple(w[i : i + run]) for i in range(len(w) - run + 1)]
    in_source = set(runs(words(source)))
    in_output = runs(words(output))
    if not in_output:
        return 0.0
    return sum(r in in_source for r in in_output) / len(in_output)


def check_validity(
    output: str,
    source: str,
    instructions: str | None = None,
    min_ratio: float = MIN_LENGTH_RATIO,
    max_ratio: float = MAX_LENGTH_RATIO,
) -> Validity:
    """Run every Tier 0 check and list all that fail.

    `instructions` is the task wording given to the model, without the note.
    Copying the note is not an echo; it is the separate "copied" check.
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
    if fragment_share(text) > MAX_FRAGMENT_SHARE:
        reasons.append("fragments")
    if copied_share(text, source) > MAX_COPIED_SHARE:
        reasons.append("copied")
    return Validity(not reasons, tuple(reasons))
