"""Fixtures for kept jargon, found in the 300-step pilot run.

Each pair is one tiny invented note with two faithful outputs. The "plain"
one puts the note's hard words into everyday ones. The "jargon" one keeps
them and only shortens the sentences. The lexical score must prefer the
plain one, and the audit detector must fire on the jargon one alone.
"""

import json
from pathlib import Path

import pytest

from env.factsheet import from_dict
from env.faithfulness import check_faithfulness
from env.reward import lexical_score
from qa.detectors import carried_jargon

PATH = Path(__file__).resolve().parent.parent / "qa" / "fixtures" / "jargon.jsonl"
FIXTURES = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
PAIRS = sorted({f["pair"] for f in FIXTURES})


def sheet_of(fixture):
    return from_dict({"note_id": fixture["id"], "note_type": "fixture", "split": "pilot", **fixture["sheet"]})


def pair(name):
    rows = {f["expect"]: f for f in FIXTURES if f["pair"] == name}
    assert set(rows) == {"plain", "jargon"}, name
    return rows["plain"], rows["jargon"]


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f["id"] for f in FIXTURES])
def test_every_output_is_faithful(fixture):
    # So the two outputs of a pair differ in wording only.
    result = check_faithfulness(fixture["source"], fixture["text"], sheet_of(fixture))
    assert result.strict, result.issues


@pytest.mark.parametrize("name", PAIRS)
def test_the_plain_output_scores_higher(name):
    plain, jargon = pair(name)
    sheet = sheet_of(plain)
    assert lexical_score(plain["text"], plain["source"], sheet) > lexical_score(jargon["text"], jargon["source"], sheet)


@pytest.mark.parametrize("name", PAIRS)
def test_handing_back_the_notes_words_scores_nothing(name):
    plain, _ = pair(name)
    assert lexical_score(plain["source"], plain["source"], sheet_of(plain)) == 0.0


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f["id"] for f in FIXTURES])
def test_the_detector_fires_on_jargon_only(fixture):
    finding = carried_jargon(fixture["source"], fixture["text"], sheet_of(fixture))
    assert finding.fired == (fixture["expect"] == "jargon"), finding
