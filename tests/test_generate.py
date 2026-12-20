"""The note generator, driven by a fake model. Nothing here calls a network."""

import json

import pytest

from data import generate as g
from data.build_pilot import load_notes

PILOT = {note.id: note for note in load_notes()}
GOOD = [PILOT["pilot-0004"], PILOT["pilot-0009"]]  # imaging reports that pass the validator


def answer_from(note) -> dict:
    sheet = note.sheet.to_dict()
    return {k: sheet[k] for k in ("anchors", "quantities", "instructions")} | {"text": note.text}


def scenarios(n):
    return {"scenarios": [{"condition": f"condition {i}", "main_medicine": "none", "outline": "x"} for i in range(n)]}


class FakeModel:
    """Answers from a script and remembers what it was asked."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, system, user, schema):
        self.prompts.append(user)
        answer = self.answers.pop(0)
        details = {"model": "fake", "stop_reason": "end_turn" if answer else "refusal",
                   "input_tokens": 1000, "output_tokens": 500}
        return answer, details


def run(tmp_path, answers, count=2, split="test_c"):
    model = FakeModel(answers)
    summary = g.generate(model, split, count, data_dir=tmp_path, log=lambda _: None)
    return summary, model


def test_accepted_notes_are_written_with_their_fact_sheets(tmp_path):
    summary, _ = run(tmp_path, [scenarios(2), answer_from(GOOD[0]), answer_from(GOOD[1])])
    assert summary["accepted"] == 2 and summary["rejected"] == 0
    notes = g.load_split("test_c", tmp_path)
    assert list(notes) == ["test_c-0001", "test_c-0002"]
    text, sheet = notes["test_c-0001"]
    assert text == " ".join(GOOD[0].text.split()) and sheet.split == "test_c"
    assert (tmp_path / "test_c" / "generation.json").exists()
    assert summary["calls"] == 3 and summary["estimated_cost_usd"] == 0.04


def test_scenarios_are_recorded_with_their_split_first(tmp_path):
    run(tmp_path, [scenarios(2), answer_from(GOOD[0]), answer_from(GOOD[1])])
    recorded = g.read_jsonl(tmp_path / "scenarios.jsonl")
    assert [(s["split"], s["condition"]) for s in recorded] == [("test_c", "condition 0"), ("test_c", "condition 1")]


def test_a_rejected_note_is_retried_with_the_reasons(tmp_path):
    short = answer_from(GOOD[0]) | {"text": "Too short to be a note."}
    summary, model = run(tmp_path, [scenarios(1), short, answer_from(GOOD[0])], count=1)
    assert summary["accepted"] == 1
    assert "Your last attempt was rejected" in model.prompts[2]
    assert "length:" in model.prompts[2]
    record = g.read_jsonl(tmp_path / "test_c" / "notes.jsonl")[0]
    assert record["generator"]["attempts"] == 2


def test_a_note_that_never_passes_is_logged_as_rejected(tmp_path):
    short = answer_from(GOOD[0]) | {"text": "Too short to be a note."}
    summary, _ = run(tmp_path, [scenarios(1)] + [short] * g.MAX_ATTEMPTS, count=1)
    assert summary["accepted"] == 0 and summary["rejected_for"]["length"] == 1
    assert not (tmp_path / "test_c" / "notes.jsonl").exists()
    (rejected,) = g.read_jsonl(tmp_path / "test_c" / "rejected.jsonl")
    assert any(p.startswith("length:") for p in rejected["problems"])


def test_a_declined_request_and_a_broken_fact_sheet_are_rejections(tmp_path):
    broken = answer_from(GOOD[1]) | {"quantities": [{"value": "6", "unit": "mm", "unit_aliases": [], "anchor": "nowhere"}]}
    answers = [scenarios(2)] + [None] * g.MAX_ATTEMPTS + [broken] * g.MAX_ATTEMPTS
    summary, _ = run(tmp_path, answers)
    assert summary["accepted"] == 0
    assert summary["rejected_for"] == {"generator": 1, "fact_sheet": 1}


def test_a_near_copy_of_an_earlier_note_is_rejected(tmp_path):
    same = [answer_from(GOOD[0])] * (1 + g.MAX_ATTEMPTS)
    summary, _ = run(tmp_path, [scenarios(2)] + same)
    assert summary["accepted"] == 1 and summary["rejected_for"] == {"near_copy": 1}


def test_a_scenario_already_used_in_another_split_is_dropped(tmp_path):
    run(tmp_path, [scenarios(1), answer_from(GOOD[0])], count=1, split="test_c")
    summary, _ = run(tmp_path, [scenarios(1)], count=1, split="test_b")
    assert summary["accepted"] == 0 and summary["rejected_for"] == {"no_scenario": 1}


def test_scenarios_are_asked_for_in_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "SCENARIO_BATCH", 1)
    second = {"scenarios": [{"condition": "another condition", "main_medicine": "none", "outline": "x"}]}
    summary, model = run(tmp_path, [scenarios(1), second, answer_from(GOOD[0]), answer_from(GOOD[1])])
    assert summary["accepted"] == 2 and summary["calls"] == 4  # two scenario requests, two notes
    # The second batch is told what the first produced.
    assert "condition 0" not in model.prompts[0].split("Do not reuse")[1]
    assert "condition 0" in model.prompts[1].split("Do not reuse")[1]


def test_a_failed_batch_loses_only_that_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "SCENARIO_BATCH", 1)
    summary, _ = run(tmp_path, [None, scenarios(1), answer_from(GOOD[0])])
    assert summary["accepted"] == 1 and summary["rejected_for"] == {"no_scenario": 1}


def test_data_files_are_written_once(tmp_path):
    run(tmp_path, [scenarios(1), answer_from(GOOD[0])], count=1)
    with pytest.raises(g.GenerationError, match="already exists"):
        run(tmp_path, [], count=1)
    with pytest.raises(g.GenerationError, match="not built by this script"):
        run(tmp_path, [], split="test_e")


def test_plan_and_prompts():
    from collections import Counter

    slots = g.plan("dev", 20, seed=0)
    assert [t for t, _ in slots[:3]] == list(g.MAIN_TYPES)
    needs = Counter(need for _, need in slots)
    assert needs["none"] == 5  # a quarter carry no instructions
    assert all(2 <= needs[action] <= 3 for action in g.ACTIONS)  # the six actions take turns
    assert g.plan("dev", 20, seed=0) == slots
    assert {need for _, need in g.plan("test_c", 6, seed=0)} == {"none"}  # imaging reports
    scenario = {"condition": "asthma", "main_medicine": "salbutamol", "outline": "x"}
    usual = g.note_prompt(scenario, "clinic_letter", "dev", "reduce", [])
    probe = g.note_prompt(scenario, "clinic_letter", "probe", "none", [])
    assert "commence" in usual and g.USUAL_UNITS in usual and 'action "reduce"' in usual
    assert g.PROBE_UNITS in probe and "NO instructions" in probe
    assert "dose of a medicine is reduced" in g.scenario_prompt("clinic_letter", ["reduce", "none"], [])


def test_the_planned_instruction_must_be_there(tmp_path):
    # pilot-0004 has no instructions, so it cannot fill a slot that needs one.
    _, _, problems = g.check(answer_from(GOOD[0]), "dev-0001", "clinic_letter", "dev", "stop", {})
    assert "plan: one instruction must have the action 'stop'" in problems


def test_schemas_are_strict():
    for schema in (g.SCENARIO_SCHEMA, g.NOTE_SCHEMA):
        assert schema["additionalProperties"] is False
        json.dumps(schema)
