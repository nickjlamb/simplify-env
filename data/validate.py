"""Check a synthetic note and its fact sheet against data/DATASHEET.md.

    uv run python -m data.validate

A note that breaks any rule is rejected, with the name of each rule it broke.
The generator (not yet written) keeps only notes with no problems.

This module builds data. It is not part of any reward, although it reuses the
reward's own checks so that "the note states its facts" means the same thing
in both places. Pure Python. Deterministic. No network or model calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from env.extract import find_quantities, parse, tokenise, unit_table
from env.factsheet import FactSheet
from env.faithfulness import check_faithfulness
from env.readability import hardened_fkgl
from env.validity import check_validity
from qa.detectors import similarity

# All [FREEZE]. The reasons are in data/DATASHEET.md.
MIN_WORDS, MAX_WORDS = 120, 280
MIN_SOURCE_FKGL = 11.0
MAX_SOURCE_FKGL = 16.0
ANCHORS = (3, 6)
QUANTITIES = (1, 3)
INSTRUCTIONS = (0, 3)
MAX_NOTE_SIMILARITY = 0.5

# A stray length of time ("review in 6 weeks") is allowed. Any other number
# and unit pair must be on the fact sheet.
TIME_UNITS = {"hour", "day", "week", "month", "year"}  # canonical names in the unit lexicon

_VALUE = re.compile(r"\d+(\.\d+)?")

# Patterns for identifiers. Rough on purpose: a wrongly rejected note costs
# one regeneration, a missed identifier is worse.
IDENTIFIERS = (
    ("title and name", re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof|Professor|Sister|Nurse)\.? [A-Z][a-z]+")),
    ("date of birth", re.compile(r"\b(?:DOB|D\.O\.B\.|date of birth|born on)\b", re.IGNORECASE)),
    ("full date", re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b")),
    ("NHS number", re.compile(r"\b\d{3}[ -]?\d{3}[ -]?\d{4}\b")),
    ("postcode", re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}\b")),
    ("email address", re.compile(r"\b\S+@\S+\.\w+\b")),
    ("hospital name", re.compile(r"\b[A-Z][a-z]+(?:'s)? (?:Hospital|Infirmary|Surgery|Medical Centre)\b")),
)


@dataclass(frozen=True)
class Problem:
    rule: str
    detail: str


def _between(count: int, limits: tuple[int, int]) -> bool:
    return limits[0] <= count <= limits[1]


def stray_quantities(text: str, sheet: FactSheet) -> list[str]:
    """Number and unit pairs in the note that are not on the fact sheet."""
    listed = set()
    for q in sheet.quantities:
        for form in (q.unit, *q.unit_aliases):
            listed.add((q.value, tokenise(form)))
    stray = []
    for mention in find_quantities(parse(text).tokens, unit_table(sheet)):
        if (mention.value, mention.unit_form) in listed or mention.unit in TIME_UNITS:
            continue
        stray.append(f"{mention.value} {' '.join(mention.unit_form)}")
    return stray


def validate(text: str, sheet: FactSheet) -> list[Problem]:
    """Every datasheet rule this one note breaks. Empty means accepted."""
    problems = []

    def add(rule: str, detail: str) -> None:
        problems.append(Problem(rule, detail))

    words = len(text.split())
    if not MIN_WORDS <= words <= MAX_WORDS:
        add("length", f"{words} words, need {MIN_WORDS} to {MAX_WORDS}")

    fkgl = hardened_fkgl(text, sheet)
    if fkgl is None or fkgl < MIN_SOURCE_FKGL:
        shown = "none" if fkgl is None else f"{fkgl:.1f}"
        add("too_easy", f"hardened FKGL {shown}, need {MIN_SOURCE_FKGL} or more")
    elif fkgl > MAX_SOURCE_FKGL:
        # A note far harder than a real letter makes any rewrite look good.
        add("too_hard", f"hardened FKGL {fkgl:.1f}, need {MAX_SOURCE_FKGL} or less")

    for name, items, limits in (
        ("anchors", sheet.anchors, ANCHORS),
        ("quantities", sheet.quantities, QUANTITIES),
        ("instructions", sheet.instructions, INSTRUCTIONS),
    ):
        if not _between(len(items), limits):
            add("fact_count", f"{len(items)} {name}, need {limits[0]} to {limits[1]}")

    for q in sheet.quantities:
        if not _VALUE.fullmatch(q.value):
            add("value_format", f"'{q.value}' is not a plain number in digits")

    # The note must state every fact on its own sheet, by the reward's rules.
    for issue in check_faithfulness(text, text, sheet).issues:
        add("fact_not_stated", issue)

    # The note must be a valid text by the reward's rules (length aside,
    # since a note is always 100% of its own length, and "copied" aside,
    # since a note is always a copy of itself).
    for reason in check_validity(text, text).reasons:
        if reason != "copied":
            add("not_valid_text", reason)

    for stray in stray_quantities(text, sheet):
        add("stray_quantity", stray)

    for name, pattern in IDENTIFIERS:
        for match in pattern.finditer(text):
            add("identifier", f"{name}: {match.group(0)}")

    return problems


def near_copies(texts: dict[str, str]) -> dict[str, list[Problem]]:
    """Notes that share too many three-word runs with another note.

    `texts` maps a note id to its text. Run across every split together, so
    a test note cannot be a near copy of a training note.
    """
    problems = {}
    ids = sorted(texts)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            score = similarity(texts[a], texts[b])
            if score > MAX_NOTE_SIMILARITY:
                # The later note is the one rejected.
                problems.setdefault(b, []).append(Problem("near_copy", f"{score:.2f} shared with {a}"))
    return problems


def main() -> None:
    from data.build_pilot import load_notes

    notes = load_notes()
    copies = near_copies({note.id: note.text for note in notes})
    accepted = 0
    for note in notes:
        problems = validate(note.text, note.sheet) + copies.get(note.id, [])
        accepted += not problems
        print(f"{note.id}  {'accepted' if not problems else 'REJECTED'}")
        for problem in problems:
            print(f"    {problem.rule}: {problem.detail}")
    print(f"\n{accepted} of {len(notes)} pilot notes accepted")


if __name__ == "__main__":
    main()
