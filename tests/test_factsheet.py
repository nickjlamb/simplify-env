import copy
import json
from pathlib import Path

import pytest

from env.factsheet import FactSheetError, from_dict, load

EXAMPLE = Path(__file__).parent / "data" / "factsheet_example.json"


@pytest.fixture
def raw() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_loads():
    sheet = load(EXAMPLE)
    assert sheet.note_id == "pilot-0001"
    assert len(sheet.anchors) == 3
    assert sheet.quantities[1].value == "2.5"
    assert sheet.anchor("hypertension").synonyms == ("high blood pressure",)


def test_round_trip(raw):
    assert from_dict(raw).to_dict() == raw


def test_value_stays_text(raw):
    raw["quantities"][0]["value"] = "2.50"
    assert from_dict(raw).quantities[0].value == "2.50"


def break_it(raw: dict, edit) -> str:
    bad = copy.deepcopy(raw)
    edit(bad)
    with pytest.raises(FactSheetError) as caught:
        from_dict(bad)
    return str(caught.value)


def test_rejects_number_value(raw):
    def edit(d):
        d["quantities"][0]["value"] = 5

    assert "quantities[0].value" in break_it(raw, edit)


def test_rejects_unknown_anchor_reference(raw):
    def edit(d):
        d["instructions"][0]["anchor"] = "ramipril"

    assert "instructions[0].anchor" in break_it(raw, edit)


def test_rejects_unknown_action(raw):
    def edit(d):
        d["instructions"][0]["action"] = "consider"

    assert "instructions[0].action" in break_it(raw, edit)


def test_rejects_misspelt_key(raw):
    def edit(d):
        d["quantites"] = d.pop("quantities")

    message = break_it(raw, edit)
    assert "missing" in message and "unknown" in message


def test_rejects_duplicate_anchor_id(raw):
    def edit(d):
        d["anchors"].append(dict(d["anchors"][0]))

    assert "duplicate id" in break_it(raw, edit)


def test_rejects_unknown_split(raw):
    def edit(d):
        d["split"] = "test_d"

    assert "split" in break_it(raw, edit)


def test_reports_every_problem(raw):
    def edit(d):
        d["quantities"][0]["value"] = "five"
        d["instructions"][1]["action"] = "avoid"

    message = break_it(raw, edit)
    assert "quantities[0].value" in message and "instructions[1].action" in message
