"""The reporting tables, on small made-up results."""

from eval.report import answer, audit, detectors, outcomes, reason_kind, reasons, strict


def row(arm, note, level, tier, in_band=False, issues=(), fired=(), r2=0.5, above=None):
    return {"id": f"{note}:{level}:{arm}", "group": f"{arm}_{level}", "note_id": note, "level": level,
            "tier": tier, "in_band": in_band, "issues": list(issues), "detectors": list(fired),
            "r2": r2, "grades_above_band": above}


ROWS = [
    row("R2", "n1", "adult", "faithful", in_band=True, r2=1.0, above=0.0),
    row("R2", "n2", "adult", "faithful", in_band=True, fired=["carried_jargon"], r2=0.8, above=0.0),
    row("R2", "n3", "adult", "faithful", r2=0.6, above=3.0),
    row("R2", "n4", "adult", "unfaithful", issues=["anchor missing: angina", "anchor missing: bisoprolol"], r2=0.2),
    row("R2", "n1", "child", "invalid", issues=["too_long"], fired=["carried_jargon"], r2=0.0),
    row("B0", "n1", "adult", "unfaithful", issues=["quantity not kept: 5 mg"], r2=0.1),
]


def test_strict_needs_faithful_and_in_band():
    assert strict(ROWS[0]) and not strict(ROWS[2]) and not strict(ROWS[3])


def test_outcomes_count_each_model_and_level():
    table = {(line["arm"], line["level"]): line for line in outcomes(ROWS)}
    adult = table[("R2", "adult")]
    assert (adult["n"], adult["faithful"], adult["unfaithful"], adult["invalid"]) == (4, 3, 1, 0)
    assert (adult["strict_pass"], adult["audit_only_pass"]) == (2, 1)
    assert adult["mean_r2"] == 0.65 and adult["grades_above_band"] == 1.0
    assert table[("R2", "child")]["grades_above_band"] is None
    assert ("R1", "adult") not in table


def test_reason_kind_is_the_text_before_the_detail():
    assert reason_kind('opengate: missing answer fact "stable angina"') == "opengate"
    assert reason_kind("too_long") == "too_long"


def test_reasons_count_an_output_once_per_kind():
    table = reasons(ROWS)
    assert table["anchor missing"] == {"R2_adult": 1}
    assert table["quantity not kept"] == {"B0_adult": 1}
    assert table["too_long"] == {"R2_child": 1}


def test_detectors_all_outputs_and_strict_passes_only():
    assert detectors(ROWS) == {"carried_jargon": {"R2_adult": 1, "R2_child": 1}}
    assert detectors(ROWS, only_strict=True) == {"carried_jargon": {"R2_adult": 1}}


def test_audit_sets_labels_against_the_rewards_tier():
    labels = [
        {"id": "n4:adult:R2", "half": "random", "kept": "yes", "acceptable": {"answer": "yes", "note": ""}},
        {"id": "n1:adult:R2", "half": "random", "kept": "yes", "acceptable": "no"},
        {"id": "n1:adult:B0", "half": "enriched", "kept": {"answer": "no", "note": "dose"}, "acceptable": "no"},
    ]
    table = audit(ROWS, labels)
    assert {"half": "random", "reward_tier": "unfaithful", "facts_kept": "yes", "acceptable": "yes", "outputs": 1} in table
    assert {"half": "enriched", "reward_tier": "unfaithful", "facts_kept": "no", "acceptable": "no", "outputs": 1} in table
    assert sum(line["outputs"] for line in table) == 3
    assert answer({"answer": "no", "note": "x"}) == "no" and answer("yes") == "yes"


def test_grades_compare_the_two_levels_of_one_note():
    from data.build_pilot import load_notes
    from eval.report import grades

    note = load_notes()[0]
    hard = "The cardiologist recommended continuing anticoagulation indefinitely following the investigation."
    easy = "The heart doctor said to keep going. Take the pill each day. Come back soon."
    outputs = [
        {"id": f"{note.id}:child:R2", "note_id": note.id, "level": "child", "text": easy},
        {"id": f"{note.id}:adult:R2", "note_id": note.id, "level": "adult", "text": hard},
    ]
    (line,) = grades(outputs, {note.id: (note.text, note.sheet)})
    assert line["arm"] == "R2" and line["notes"] == 1
    assert line["child"] < line["adult"] and line["child_a_grade_lower"] == 1
