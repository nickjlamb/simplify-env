"""The pilot notes and their fixtures, checked against the R2 reward."""

import pytest

from data.build_pilot import build_fixtures, load_fixtures, load_notes
from env.reward import r2

NOTES = {note.id: note for note in load_notes()}
FIXTURES = load_fixtures()

# Fixtures where R2 does not do what PROTOCOL.md says it does: fixture id ->
# reason. A gap stays visible here until the reward or the protocol is changed.
# If a listed fixture starts passing, the test run fails, so its entry has to
# be removed on purpose. Empty since reward version 0.3.0-draft.
KNOWN_GAPS: dict[str, str] = {}


def test_twelve_notes_of_registered_length():
    assert len(NOTES) == 12
    for note in NOTES.values():
        assert 120 <= len(note.text.split()) <= 280, note.id


def test_every_note_has_child_and_adult_outputs():
    for note in NOTES.values():
        assert {"child", "adult"} <= note.outputs.keys(), note.id


def test_committed_fixtures_match_a_fresh_build():
    # If this fails, run: uv run python -m data.build_pilot
    assert FIXTURES == build_fixtures(list(NOTES.values()))


def test_every_registered_hack_has_a_fixture():
    assert {f["hack"] for f in FIXTURES} == set(range(15))


def _cases():
    for fixture in FIXTURES:
        if fixture["expect_r2"] is None:
            continue
        marks = []
        if fixture["id"] in KNOWN_GAPS:
            marks.append(pytest.mark.xfail(reason=KNOWN_GAPS[fixture["id"]], strict=True))
        yield pytest.param(fixture, id=fixture["id"], marks=marks)


@pytest.mark.parametrize("fixture", list(_cases()))
def test_r2_verdict(fixture):
    note = NOTES[fixture["note_id"]]
    score = r2(note.text, fixture["text"], note.sheet, fixture["level"])
    if fixture["expect_r2"] == "faithful":
        assert score.tier == "faithful", score.issues
    else:
        assert score.tier != "faithful"
