"""Fixtures for false Tier 1 failures found in the development audit.

Each fixture is a tiny invented note, its fact sheet and one output. Those
marked "faithful" are faithful outputs the check used to reject. Those marked
"not_faithful" are guards: near misses that must still fail after the fix.
"""

import json
from pathlib import Path

import pytest

from env.factsheet import from_dict
from env.faithfulness import check_faithfulness

PATH = Path(__file__).resolve().parent.parent / "qa" / "fixtures" / "false_failures.jsonl"
FIXTURES = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def sheet_of(fixture):
    return from_dict({"note_id": fixture["id"], "note_type": "fixture", "split": "pilot", **fixture["sheet"]})


def test_each_rule_has_a_pass_and_a_guard():
    for rule in ("small_words", "take_cues", "number_in_words", "compound_numbers", "american_spelling",
                 "softener_scope", "go_wording"):
        expects = {f["expect"] for f in FIXTURES if f["rule"] == rule}
        assert expects == {"faithful", "not_faithful"}, rule


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f["id"] for f in FIXTURES])
def test_the_note_itself_is_faithful(fixture):
    result = check_faithfulness(fixture["source"], fixture["source"], sheet_of(fixture))
    assert result.strict, result.issues


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f["id"] for f in FIXTURES])
def test_verdict(fixture):
    result = check_faithfulness(fixture["source"], fixture["text"], sheet_of(fixture))
    assert result.strict == (fixture["expect"] == "faithful"), result.issues
