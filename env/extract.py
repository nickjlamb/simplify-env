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
from env.lists import NUMBER_ONES, NUMBER_TENS, SMALL_WORDS, UNIT_LEXICON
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


def _level_small_words(tokens: Tokens) -> Tokens:
    """Replace every small word ("the", "your", "a" ...) by "the"."""
    return tuple("the" if t in SMALL_WORDS else t for t in tokens)


def anchor_spans(tokens: Tokens, anchor: Anchor) -> list[tuple[int, int]]:
    """(start, end) of every mention of the anchor's term or a synonym.

    Small words are interchangeable: "blood in the urine" is found in "blood
    in your urine". Every other word must match exactly. Swapping one token
    for another keeps the positions the same.
    """
    levelled = _level_small_words(tokens)
    spans = []
    for form in (anchor.term, *anchor.synonyms):
        phrase = _level_small_words(tokenise(form))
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
    else:
        return None
    if i + used < len(tokens) and tokens[i + used] == "hundred":  # "two hundred"
        value *= 100
        used += 1
    return str(value), used, True


def find_quantities(tokens: Tokens, table: dict[Tokens, str]) -> list[QuantityMention]:
    """Every number that is directly followed by a known unit."""
    longest = max((len(form) for form in table), default=0)
    found = []
    i = 0
    while i < len(tokens):
        number = _number_at(tokens, i)
        if number is None:
            i += 1
            continue
        value, used, in_words = number
        after = i + used
        for size in range(longest, 0, -1):  # try the longest unit first
            form = tokens[after : after + size]
            if len(form) == size and form in table:
                found.append(QuantityMention(value, form, table[form], i, in_words))
                used += size
                break
        i += used
    return found
