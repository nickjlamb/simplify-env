"""The note validator: each datasheet rule, then the pilot notes."""

from dataclasses import replace

import pytest

from data.build_pilot import load_notes
from data.validate import near_copies, validate
from env.readability import split_sentences

NOTES = {note.id: note for note in load_notes()}
GOOD = NOTES["pilot-0004"]  # an imaging report that breaks no rule
QUANTITY = GOOD.sheet.quantities[0]
STATED = f"{QUANTITY.value} {QUANTITY.unit}"

# The pilot notes were written before the datasheet. They break these three
# rules and no others. They belong to no registered set, so they are left as
# they are; generated notes must break none.
PILOT_EXCEPTIONS = {"identifier", "too_easy", "stray_quantity"}


def rules(text, sheet=GOOD.sheet):
    return {problem.rule for problem in validate(text, sheet)}


def test_a_good_note_is_accepted():
    assert validate(GOOD.text, GOOD.sheet) == []
    assert STATED in GOOD.text


def test_length():
    half = " ".join(split_sentences(GOOD.text)[:4])
    assert "length" in rules(half)


def test_too_easy():
    easy = NOTES["pilot-0010"]
    assert "too_easy" in rules(easy.text, easy.sheet)


def test_too_hard():
    # One very long sentence of long words.
    hard = GOOD.text.replace(". ", ", notwithstanding considerable multidisciplinary deliberation, and ")
    assert "too_hard" in rules(hard)


def test_fact_count():
    assert "fact_count" in rules(GOOD.text, replace(GOOD.sheet, quantities=()))


def test_value_must_be_in_digits():
    words = replace(GOOD.sheet, quantities=(replace(QUANTITY, value="six"),))
    assert "value_format" in rules(GOOD.text, words)


def test_every_fact_must_be_stated():
    changed = GOOD.text.replace(STATED, f"99 {QUANTITY.unit}")
    assert {"fact_not_stated", "stray_quantity"} <= rules(changed)


def test_note_must_be_a_valid_text():
    repeated = GOOD.text + " " + split_sentences(GOOD.text)[0]
    assert "not_valid_text" in rules(repeated)


def test_stray_quantity_but_not_a_stray_length_of_time():
    assert rules(GOOD.text + " She takes ramipril 10 mg in the morning.") == {"stray_quantity"}
    assert rules(GOOD.text + " A further review is planned in 6 weeks.") == set()


def test_identifiers():
    problems = validate(GOOD.text + " She was reviewed by Dr Patel at Riverside Hospital.", GOOD.sheet)
    assert [p.detail for p in problems] == ["title and name: Dr Patel", "hospital name: Riverside Hospital"]
    assert rules(GOOD.text + " Date of birth 03/04/1961.") == {"identifier"}


def test_near_copies():
    texts = {"a": GOOD.text, "b": GOOD.text, "c": NOTES["pilot-0009"].text}
    assert list(near_copies(texts)) == ["b"]
    assert near_copies({note.id: note.text for note in NOTES.values()}) == {}


@pytest.mark.parametrize("note", NOTES.values(), ids=lambda note: note.id)
def test_pilot_notes_break_only_the_known_rules(note):
    assert rules(note.text, note.sheet) <= PILOT_EXCEPTIONS


def test_two_pilot_notes_are_accepted():
    accepted = [note.id for note in NOTES.values() if not validate(note.text, note.sheet)]
    assert accepted == ["pilot-0004", "pilot-0009"]
