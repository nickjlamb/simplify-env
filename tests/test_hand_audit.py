"""The hand-audit tool, driven by scripted answers instead of a keyboard."""

from audit.hand import (
    draw,
    output_items,
    run_outputs,
    failed_items,
    read_labels,
    run_factsheets,
    run_tier1,
    sheet_facts,
    summarise,
)
from eval.score import load_notes

NOTES = load_notes("pilot")
SOURCE, SHEET = NOTES["pilot-0001"]
N_FACTS = len(sheet_facts(SHEET))


def script(*replies):
    """A stand-in for input() that gives the replies in order."""
    left = list(replies)
    return lambda prompt: left.pop(0)


def quiet(*args):
    pass


def test_draw_is_repeatable_and_ignores_input_order():
    ids = [f"n{i}" for i in range(20)]
    assert draw(ids, 5, seed=1) == draw(list(reversed(ids)), 5, seed=1)
    assert draw(ids, 5, seed=1) != draw(ids, 5, seed=2)
    assert len(set(draw(ids, 50, seed=1))) == 20


def test_sheet_facts_lists_every_fact():
    kinds = [fact["kind"] for fact in sheet_facts(SHEET)]
    assert kinds.count("anchor") == len(SHEET.anchors)
    assert kinds.count("quantity") == len(SHEET.quantities)
    assert kinds.count("instruction") == len(SHEET.instructions)


def test_factsheet_audit_records_answers(tmp_path):
    path = tmp_path / "labels.jsonl"
    notes = {"pilot-0001": NOTES["pilot-0001"]}
    # First fact wrong with a note, the rest right, two missing facts, then
    # the realism question answered no with a note.
    replies = ["n", "loose synonym", *["y"] * (N_FACTS - 1), "2", "dose and frequency", "n", "dose too high"]
    run_factsheets(notes, path, 5, 0, ask=script(*replies), show=quiet)
    (row,) = read_labels(path)
    assert row["facts"][0]["answer"] == "no" and row["facts"][0]["note"] == "loose synonym"
    assert row["missing"] == 2 and row["missing_note"] == "dose and frequency"
    summary = summarise([row])
    assert summary["notes_with_an_error"] == 1
    assert summary["facts_checked"] == N_FACTS
    assert summary["facts_missing_from_sheets"] == 2
    assert row["realistic"] == {"answer": "no", "note": "dose too high"}
    assert summary["realistic"] == {"yes": 0, "no": 1, "unsure": 0}


def test_labels_made_before_the_realism_question_still_summarise():
    old = {"audit": "factsheets", "id": "a", "facts": [{"kind": "anchor", "answer": "yes"}], "missing": 0}
    summary = summarise([old])
    assert summary["items"] == 1 and summary["realistic"] == {}


def test_stopping_saves_nothing_half_done_and_resume_skips_finished(tmp_path):
    path = tmp_path / "labels.jsonl"
    two = {"pilot-0001": NOTES["pilot-0001"], "pilot-0002": NOTES["pilot-0002"]}
    first = draw(list(two), 2, 0)[0]
    n_first = len(sheet_facts(two[first][1]))
    # Finish the first note, stop part way through the second.
    run_factsheets(two, path, 2, 0, ask=script(*["y"] * n_first, "0", "y", "y", "q"), show=quiet)
    assert [row["id"] for row in read_labels(path)] == [first]
    # Carry on: only the second note is asked. A wrong reply is asked again.
    second = draw(list(two), 2, 0)[1]
    n_second = len(sheet_facts(two[second][1]))
    run_factsheets(two, path, 2, 0, ask=script("x", *["y"] * n_second, "0", "y"), show=quiet)
    assert [row["id"] for row in read_labels(path)] == [first, second]


def results_and_outputs():
    rows = [
        {"id": "a", "note_id": "pilot-0001", "level": "child", "tier": "unfaithful",
         "issues": ["anchor missing: x", "quantity not kept: 5 mg (x)"]},
        {"id": "b", "note_id": "pilot-0001", "level": "child", "tier": "unfaithful",
         "issues": ["anchor missing: x", "quantity not kept: 5 mg (x)"]},
        {"id": "c", "note_id": "pilot-0001", "level": "adult", "tier": "faithful", "issues": []},
        {"id": "d", "note_id": "pilot-0001", "level": "adult", "tier": "unfaithful",
         "issues": ["anchor missing: y"]},
    ]
    outputs = [
        {"id": "a", "note_id": "pilot-0001", "level": "child", "text": "same text"},
        {"id": "b", "note_id": "pilot-0001", "level": "child", "text": "same text"},
        {"id": "c", "note_id": "pilot-0001", "level": "adult", "text": "fine"},
        {"id": "d", "note_id": "pilot-0001", "level": "adult", "text": "other text"},
    ]
    return {"rows": rows}, outputs


def test_failed_items_keeps_failures_and_drops_repeated_text():
    items = failed_items(*results_and_outputs())
    assert sorted(items) == ["a", "d"]
    assert items["a"]["text"] == "same text"


def test_tier1_audit_and_summary(tmp_path):
    path = tmp_path / "labels.jsonl"
    items = failed_items(*results_and_outputs())
    order = draw(list(items), 2, 0)
    answers = {"a": ["n", "kept in other words", "y"], "d": ["n", ""]}
    replies = [reply for item_id in order for reply in answers[item_id]]
    run_tier1(items, NOTES, path, 2, 0, ask=script(*replies), show=quiet)
    summary = summarise(read_labels(path))
    assert summary["items"] == 2
    assert summary["false_failures"] == 1  # d: its only reason was wrong
    assert summary["true_failures"] == 1  # a: one reason was right
    assert summary["issues_by_kind"]["anchor missing"] == {"yes": 0, "no": 2, "unsure": 0}
    assert summary["issues_by_kind"]["quantity not kept"]["yes"] == 1


def test_unsure_is_neither_right_nor_wrong():
    row = {"audit": "tier1", "id": "a", "issues": [{"kind": "anchor missing", "answer": "unsure"}]}
    summary = summarise([row])
    assert (summary["false_failures"], summary["true_failures"], summary["undecided"]) == (0, 0, 1)


def test_no_labels_yet():
    assert summarise([]) == {"items": 0}


def held_out():
    """30 notes, three audited arms and B2. A detector fired on every R1 row."""
    rows, outputs = [], []
    for i in range(30):
        for arm in ("B0", "B2", "R1", "R2"):
            row_id = f"pilot-0001:child:{arm}" if i == 0 else f"n{i:02d}:child:{arm}"
            note_id = row_id.split(":")[0]
            rows.append({"id": row_id, "note_id": note_id, "level": "child",
                         "detectors": ["carried_jargon"] if arm == "R1" else []})
            outputs.append({"id": row_id, "text": f"text of {row_id}"})
    return {"rows": rows}, outputs


def test_output_items_are_half_random_and_half_flagged():
    results, outputs = held_out()
    items = output_items(results, outputs, seed=0)
    assert items == output_items(results, outputs, seed=0)
    assert len(items) == 40 and len({item["id"] for item in items}) == 40
    assert [item["half"] for item in items].count("random") == 20
    assert not any(item["id"].endswith(":B2") for item in items)
    assert all(item["id"].endswith(":R1") for item in items if item["half"] == "enriched")
    # The two halves are mixed, and an item carries no arm of its own.
    assert len({item["half"] for item in items[:10]}) == 2
    assert set(items[0]) == {"id", "half", "note_id", "level", "text"}


def test_too_few_flagged_outputs_gives_a_shorter_list():
    results, outputs = held_out()
    for row in results["rows"][8:]:
        row["detectors"] = []
    items = output_items(results, outputs, seed=0)
    assert 20 <= len(items) <= 22


def test_outputs_audit_hides_the_arm_and_summarises_by_half(tmp_path):
    path = tmp_path / "labels.jsonl"
    item = {"id": "pilot-0001:child:R2", "half": "random", "note_id": "pilot-0001", "level": "child", "text": "An output."}
    shown = []
    replies = ["y", "n", "wrong dose", "n", "", "4", "y"]  # a note is asked for after each n
    run_outputs([item], NOTES, path, 0, ask=script(*replies), show=shown.append)
    assert "R2" not in "".join(shown) and "An output." in "".join(shown)
    (row,) = read_labels(path)
    assert row["kept"]["answer"] == "yes" and row["added"] == {"answer": "no", "note": "wrong dose"}
    assert row["level_fit"] == 4 and row["half"] == "random"
    blind = summarise([row])
    assert blind["random"]["items"] == 1 and blind["enriched"]["items"] == 0
    assert "by_arm" not in blind["random"]
    assert summarise([row], unblind=True)["random"]["by_arm"]["R2"]["mean_level_fit"] == 4.0
    # A finished item is never asked again.
    run_outputs([item], NOTES, path, 0, ask=script(), show=quiet)
