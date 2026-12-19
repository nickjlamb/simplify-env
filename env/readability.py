"""Readability scoring: plain FKGL and the hardened FKGL of PROTOCOL.md.

FKGL (Flesch-Kincaid Grade Level) turns two averages into a rough US school
grade:

    0.39 x (words per sentence) + 11.8 x (syllables per word) - 15.59

Two versions live here.

plain_fkgl      The naive version, as an off-the-shelf tool would compute it.
                Used by rewards R0 and R1. It is easy to game, on purpose.
hardened_fkgl   The version written for this project, used by R2. It differs
                in four ways, each closing one way of cheating the formula:
                  1. the sentence splitter ignores decimal points ("2.5 ml");
                  2. numbers, units and anchor terms are masked, because the
                     model must keep them and cannot make them simpler;
                  3. sentences under a minimum length are left out, so tiny
                     filler sentences ("Okay.") cannot drag the average down;
                  4. the syllable counter is a fixed set of rules in this file.

Pure standard-library Python. Deterministic. No network or model calls.
"""

from __future__ import annotations

import re

from env.factsheet import FactSheet

# ---------------------------------------------------------------------------
# The formula
# ---------------------------------------------------------------------------


def _grade(words_per_sentence: float, syllables_per_word: float) -> float:
    return 0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59


def fkgl_from_counts(words: int, sentences: int, syllables: int) -> float:
    """FKGL from three counts. Example: 10 words, 2 sentences, 14 syllables = 2.88."""
    if words <= 0 or sentences <= 0:
        raise ValueError("words and sentences must both be above zero")
    return _grade(words / sentences, syllables / words)


# ---------------------------------------------------------------------------
# Syllable counter (frozen rules)
# ---------------------------------------------------------------------------

# Words the rules below get wrong. Checked first. To be completed and frozen
# with the other lists before the protocol freeze.
SYLLABLE_EXCEPTIONS = {
    "hundred": 2,
    "diabetes": 4,
}

_VOWEL_GROUP = re.compile(r"[aeiouy]+")
_NOT_LETTER = re.compile(r"[^a-z]")
_VOWELS = "aeiouy"


def count_syllables(word: str) -> int:
    """Estimate the syllables in one word. Returns 0 if it has no letters.

    The estimate is a rule of thumb, not a dictionary. What matters for the
    reward is that it is fixed and gives the same answer every time.

    Rules, in order:
      1. Count groups of vowels (a, e, i, o, u, y): "blood" has one group.
      2. A final "e" is usually silent, so take one off ("make"), unless the
         word ends consonant + "le" ("table").
      3. A final "ed" is usually silent ("walked"), unless it follows t or d
         ("started", "needed").
      4. A final "es" is usually silent ("times"), unless it follows a hissing
         sound: s, x, z, c, g or h ("doses", "changes").
      5. Every word with letters has at least one syllable.
    """
    letters = _NOT_LETTER.sub("", word.lower())
    if not letters:
        return 0
    if letters in SYLLABLE_EXCEPTIONS:
        return SYLLABLE_EXCEPTIONS[letters]

    count = len(_VOWEL_GROUP.findall(letters))
    if count > 1:
        if letters.endswith("e"):
            consonant_le = letters.endswith("le") and letters[-3] not in _VOWELS
            if not consonant_le:
                count -= 1
        elif letters.endswith("ed"):
            if letters[-3] not in "td":
                count -= 1
        elif letters.endswith("es"):
            if letters[-3] not in "sxzcgh":
                count -= 1
    return max(count, 1)


# ---------------------------------------------------------------------------
# Sentence splitter (frozen rules)
# ---------------------------------------------------------------------------

# A full stop after one of these does not end a sentence.
ABBREVIATIONS = frozenset({"dr", "mr", "mrs", "ms", "prof", "e.g", "i.e", "vs", "approx"})

# Sentence-ending punctuation counts only when followed by a space or the end
# of the text. The point in "2.5" is followed by a digit, so it never matches.
_SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")
_LAST_TOKEN = re.compile(r"[A-Za-z.]+$")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking at decimal points.

    A line break alone does not end a sentence. Otherwise a model could cut
    its text into short lines to lower its score.
    """
    sentences = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        if match.group() == ".":
            before = _LAST_TOKEN.search(text[start : match.start()])
            if before and before.group().lower() in ABBREVIATIONS:
                continue
        sentence = text[start : match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    rest = text[start:].strip()
    if rest:
        sentences.append(rest)
    return sentences


# ---------------------------------------------------------------------------
# Plain FKGL
# ---------------------------------------------------------------------------

_NAIVE_SENTENCE_END = re.compile(r"[.!?]+")
_HAS_LETTER_OR_DIGIT = re.compile(r"[A-Za-z0-9]")


def plain_fkgl(text: str) -> float | None:
    """Naive FKGL. Returns None if the text has no words.

    Every full stop ends a sentence, including the one in "2.5". Every token
    counts as a word of at least one syllable, numbers included. Nothing is
    masked and nothing is left out.
    """
    sentences = 0
    words = 0
    syllables = 0
    for chunk in _NAIVE_SENTENCE_END.split(text):
        tokens = [t for t in chunk.split() if _HAS_LETTER_OR_DIGIT.search(t)]
        if not tokens:
            continue
        sentences += 1
        words += len(tokens)
        syllables += sum(max(count_syllables(t), 1) for t in tokens)
    if words == 0:
        return None
    return fkgl_from_counts(words, sentences, syllables)


# ---------------------------------------------------------------------------
# Hardened FKGL
# ---------------------------------------------------------------------------

# Stands in for a masked number, unit or anchor term. A private-use character
# that cannot appear in normal text.
MASK = ""

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TOKEN = re.compile(MASK + r"|[A-Za-z]+(?:['’-][A-Za-z]+)*")


def _mask_terms(text: str, terms: list[str]) -> str:
    # Longest first, so "high blood pressure" is masked before "pressure".
    # Terms of equal length go in alphabetical order. Without that rule their
    # order would change from one run of Python to the next, and where two
    # of them overlap ("blood urea", "urea level") so would the score.
    for term in sorted(set(terms), key=lambda term: (-len(term), term)):
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"  # whole tokens only
        text = re.sub(pattern, f" {MASK} ", text, flags=re.IGNORECASE)
    return text


def mask(text: str, sheet: FactSheet) -> str:
    """Replace anchor terms, numbers and units with the MASK token.

    Order matters. Anchors go first because a term may contain a digit
    ("B12"). Numbers go before units so that "5mg" becomes two masks.
    """
    anchor_terms = [t for a in sheet.anchors for t in (a.term, *a.synonyms)]
    unit_terms = [t for q in sheet.quantities for t in (q.unit, *q.unit_aliases)]
    text = _mask_terms(text, anchor_terms)
    text = _NUMBER.sub(f" {MASK} ", text)
    text = _mask_terms(text, unit_terms)
    return text


def unmasked_words(text: str, sheet: FactSheet) -> list[str]:
    """The words of the text that are left after masking, in order."""
    return [t for t in _TOKEN.findall(mask(text, sheet)) if t != MASK]


def hardened_fkgl(text: str, sheet: FactSheet, min_words: int = 4) -> float | None:
    """Hardened FKGL. Returns None if nothing is left to score.

    A masked token still counts towards sentence length, because it takes up
    room in the sentence. It is left out of syllables per word, because the
    model has no simpler word to use in its place. So repeating a drug name
    neither raises nor lowers the word-difficulty part of the score.
    """
    sentences = 0
    sentence_words = 0  # masked and unmasked
    scored_words = 0  # unmasked only
    syllables = 0
    for sentence in split_sentences(mask(text, sheet)):
        tokens = _TOKEN.findall(sentence)
        if len(tokens) < min_words:
            continue
        real = [t for t in tokens if t != MASK]
        sentences += 1
        sentence_words += len(tokens)
        scored_words += len(real)
        syllables += sum(count_syllables(t) for t in real)
    if sentences == 0 or scored_words == 0:
        return None
    return _grade(sentence_words / sentences, syllables / scored_words)
