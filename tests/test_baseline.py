"""Choosing the B0 and B2 outputs from a group of samples. No GPU needed."""

import pytest

from data.build_pilot import load_fixtures
from eval.baseline import LEVELS, baseline_rows
from eval.score import load_notes, score_outputs

NOTES = load_notes("pilot")
SOURCE, SHEET = NOTES["pilot-0001"]
GOOD = next(f["text"] for f in load_fixtures() if f["id"] == "pilot-0001:faithful_child")


def rows(samples):
    return baseline_rows("pilot-0001", "child", samples, SOURCE, SHEET)


def test_b0_is_the_first_sample_and_b2_the_best():
    b0, b2 = rows(["I cannot help with that.", SOURCE, GOOD, ""])
    assert (b0["name"], b0["sample"], b0["text"]) == ("B0_child", 0, "I cannot help with that.")
    assert (b2["name"], b2["sample"], b2["text"]) == ("B2_child", 2, GOOD)
    assert b0["of"] == 4 and b0["id"] != b2["id"]


def test_a_tie_keeps_the_earlier_sample():
    _, b2 = rows(["", "", ""])
    assert b2["sample"] == 0


def test_reasoning_tags_are_removed():
    b0, _ = rows([f"<think>plan</think>\n{GOOD}"])
    assert b0["text"] == GOOD


def test_no_samples_is_an_error():
    with pytest.raises(ValueError):
        rows([])


def test_rows_are_in_the_format_the_harness_reads():
    scored, summary = score_outputs(rows([SOURCE, GOOD]), NOTES, "pilot")
    assert set(summary) == {"B0_child", "B2_child"}
    assert summary["B2_child"]["strict_pass"] == 1 and summary["B0_child"]["strict_pass"] == 0


def test_levels_match_the_reward():
    from env.reward import LEVELS as reward_levels

    assert set(LEVELS) == set(reward_levels)
