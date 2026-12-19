"""Reading the log of a pilot training run. No GPU needed."""

from data.build_pilot import load_fixtures
from eval.score import load_notes, score_outputs
from train.pilot import add_steps, as_outputs, blocks, measure, table
from train.rewards import make_reward

NOTES = load_notes("pilot")
GOOD = next(f for f in load_fixtures() if f["id"] == "pilot-0001:faithful_child")["text"]
SOURCE = NOTES["pilot-0001"][0]


def run(outputs):
    """Score outputs for pilot-0001 as the trainer would, and return the log."""
    log = []
    make_reward(NOTES, "R2", log)(completions=outputs, note_id=["pilot-0001"] * len(outputs), level=["child"] * len(outputs))
    return log


def test_the_log_keeps_the_text():
    assert run([GOOD])[0]["text"] == GOOD


def test_steps_are_numbered_and_a_part_group_is_dropped():
    records = add_steps(run([GOOD, "", GOOD, "", GOOD]), group_size=2)
    assert [(r["step"], r["sample"]) for r in records] == [(1, 0), (1, 1), (2, 0), (2, 1)]


def test_measure_separates_a_copy_from_a_rewrite():
    good, copy = (measure(r, NOTES) for r in run([GOOD, SOURCE]))
    assert copy == {"copied": 1.0, "grade_drop": 0.0}
    assert good["copied"] < 0.5 and good["grade_drop"] > 1.0


def test_blocks_count_tiers_and_near_copies():
    # Step 1: two copies of the note. Step 2: two faithful rewrites.
    records = add_steps(run([SOURCE, SOURCE, GOOD, GOOD]), group_size=2)
    first, second = blocks(records, NOTES, size=1)
    assert (first["steps"], first["invalid"], first["copied"], first["not_simpler"]) == ("1-1", 2, 2, 2)
    assert first["mean_reward"] == 0.0 and first["max_copied_share"] == 1.0
    assert (second["steps"], second["faithful"]) == ("2-2", 2)
    assert second["mean_reward"] > 0.9
    assert len(table([first, second]).splitlines()) == 3


def test_one_block_can_hold_several_steps():
    records = add_steps(run([GOOD] * 6), group_size=2)
    (only,) = blocks(records, NOTES, size=10)
    assert (only["steps"], only["outputs"]) == ("1-3", 6)


def test_blocks_go_to_the_scoring_harness():
    records = add_steps(run([SOURCE, SOURCE, GOOD, GOOD]), group_size=2)
    outputs = as_outputs(records, 1, 1, "first") + as_outputs(records, 2, 2, "last")
    assert len({row["id"] for row in outputs}) == 4
    rows, summary = score_outputs(outputs, NOTES, "pilot")
    assert summary["first_child"]["faithful"] == 0
    assert summary["last_child"]["faithful"] == 2
