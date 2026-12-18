"""Find facts in a piece of text: anchor terms, and numbers with units.

This module only finds things. Deciding whether an output is faithful is the
job of env/faithfulness.py.

The main idea is whole-token matching. Text is cut into tokens (words and
numbers) and every search compares whole tokens. So the value "5" is found in
"5 mg" and "5mg" but not inside "15 mg" or "2.5 mg", and the unit "mg" is not
found inside another word.

Pure standard-library Python. Deterministic. No network or model calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from env.factsheet import Anchor, FactSheet
from env.lists import (
    FORTNIGHT_WORDS,
    INTERVAL_WORDS,
    NUMBER_ONES,
    NUMBER_TENS,
    SINGLE_WORD,
    SMALL_WORDS,
    UNIT_LEXICON,
)
from env.readability import split_sentences

# A token is a number ("5", "2.5"), a word ("don't"), or one of % , ;
# Commas and semicolons are kept because they mark the edges of clauses.
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)*|[%,;]")
_DIGITS = re.compile(r"\d+(?:\.\d+)?")

Tokens = tuple[str, ...]


def tokenise(text: str) -> Tokens:
    """Lower-case the text and cut it into tokens. "5mg" becomes "5", "mg"."""
    return tuple(_TOKEN.findall(text.lower().replace("’", "'")))


def find_phrase(tokens: Tokens, phrase: Tokens) -> list[int]:
    """Every position where the whole phrase starts in the tokens."""
    n = len(phrase)
    if n == 0:
        return []
    return [i for i in range(len(tokens) - n + 1) if tokens[i : i + n] == phrase]


def has_any(tokens: Tokens, phrases) -> bool:
    """True if any of the phrases (plain strings) occurs as whole tokens."""
    return any(find_phrase(tokens, tokenise(p)) for p in phrases)


@dataclass(frozen=True)
class Doc:
    """A text cut into sentences, each cut into tokens."""

    sentences: tuple[Tokens, ...]

    @property
    def tokens(self) -> Tokens:
        return tuple(t for s in self.sentences for t in s)

    def sentence_bounds(self) -> list[tuple[int, int]]:
        """(start, end) of each sentence as positions in self.tokens."""
        bounds = []
        start = 0
        for s in self.sentences:
            bounds.append((start, start + len(s)))
            start += len(s)
        return bounds


def parse(text: str) -> Doc:
    sentences = (tokenise(s) for s in split_sentences(text))
    return Doc(tuple(s for s in sentences if s))


# --- anchors ---------------------------------------------------------------


def _level(tokens: Tokens) -> Tokens:
    """Make tokens compare equal when they differ only in ways we accept.

    Every small word ("the", "your", "a" ...) becomes "the". The British
    spellings "ae" and "oe" become "e", so "haemoglobin" equals "hemoglobin"
    and "oedema" equals "edema". Both sides of a comparison are levelled.
    """
    return tuple("the" if t in SMALL_WORDS else t.replace("ae", "e").replace("oe", "e") for t in tokens)


def anchor_spans(tokens: Tokens, anchor: Anchor) -> list[tuple[int, int]]:
    """(start, end) of every mention of the anchor's term or a synonym.

    Small words are interchangeable: "blood in the urine" is found in "blood
    in your urine". British and American "ae"/"oe" spellings are equal. Every
    other word must match exactly. Swapping one token for another keeps the
    positions the same.
    """
    levelled = _level(tokens)
    spans = []
    for form in (anchor.term, *anchor.synonyms):
        phrase = _level(tokenise(form))
        spans += [(i, i + len(phrase)) for i in find_phrase(levelled, phrase)]
    return sorted(set(spans))


# --- quantities ------------------------------------------------------------


@dataclass(frozen=True)
class QuantityMention:
    value: str  # digits as text; a number written in words is converted
    unit_form: Tokens  # the unit exactly as written, tokenised
    unit: str  # canonical unit, so "milligrams" and "mg" compare equal
    index: int  # position of the number in the tokens
    in_words: bool  # True for "five mg"


def unit_table(sheet: FactSheet) -> dict[Tokens, str]:
    """Map every known unit spelling to one canonical name.

    Starts from the general lexicon, then adds the fact sheet's own units and
    aliases. A sheet unit that shares a spelling with the lexicon joins that
    lexicon entry.
    """
    table: dict[Tokens, str] = {}
    for canonical, forms in UNIT_LEXICON.items():
        for form in (canonical, *forms):
            table[tokenise(form)] = canonical
    for q in sheet.quantities:
        forms = [tokenise(f) for f in (q.unit, *q.unit_aliases)]
        forms = [f for f in forms if f]
        canonical = next((table[f] for f in forms if f in table), q.unit.lower())
        for form in forms:
            table.setdefault(form, canonical)
    return table


def _number_at(tokens: Tokens, i: int) -> tuple[str, int, bool] | None:
    """Read a number starting at position i: (value, tokens used, in_words)."""
    token = tokens[i]
    if _DIGITS.fullmatch(token):
        return token, 1, False
    used = 1
    if token in NUMBER_TENS:
        value = NUMBER_TENS[token]
        following = tokens[i + 1] if i + 1 < len(tokens) else ""
        if 1 <= NUMBER_ONES.get(following, 0) <= 9:  # "twenty five"
            value += NUMBER_ONES[following]
            used = 2
    elif token in NUMBER_ONES:
        value = NUMBER_ONES[token]
    elif token == SINGLE_WORD:  # "a single drop" is 1 drop
        value = 1
    else:
        return None
    if i + used < len(tokens) and tokens[i + used] == "hundred":  # "two hundred"
        value *= 100
        used += 1
    return str(value), used, True


def _unit_at(tokens: Tokens, i: int, table: dict[Tokens, str], longest: int) -> tuple[Tokens, str] | None:
    """The known unit that starts at position i: (as written, canonical)."""
    for size in range(longest, 0, -1):  # try the longest unit first
        form = tokens[i : i + size]
        if len(form) == size and form in table:
            return form, table[form]
    return None


def find_quantities(tokens: Tokens, table: dict[Tokens, str]) -> list[QuantityMention]:
    """Every number with a known unit.

    Usually the unit comes straight after the number ("5 mg"). Three other
    shapes are read as well:
      - "fortnight" and "fortnightly" count as 2 weeks
      - "two-monthly" or "6 weekly" count as 2 months and 6 weeks (not for
        the number 1: "take one weekly" is about one tablet, not one week)
      - the first number of a range takes the unit of the second, so
        "twelve to eighteen months" gives 12 months and 18 months
    """
    longest = max((len(form) for form in table), default=0)
    found = []
    i = 0
    while i < len(tokens):
        if tokens[i] in FORTNIGHT_WORDS:
            found.append(QuantityMention("2", (tokens[i],), "week", i, True))
            i += 1
            continue
        number = _number_at(tokens, i)
        if number is None:
            i += 1
            continue
        value, used, in_words = number
        after = i + used
        following = tokens[after] if after < len(tokens) else ""
        unit = _unit_at(tokens, after, table, longest)
        if unit is not None:
            used += len(unit[0])
        elif following in INTERVAL_WORDS and value != "1":
            unit = ((following,), INTERVAL_WORDS[following])
            used += 1
        elif following == "to" and after + 1 < len(tokens):
            second = _number_at(tokens, after + 1)
            if second is not None:  # the second number is read on its own next
                unit = _unit_at(tokens, after + 1 + second[1], table, longest)
        if unit is not None:
            found.append(QuantityMention(value, unit[0], unit[1], i, in_words))
        i += used
    return found
