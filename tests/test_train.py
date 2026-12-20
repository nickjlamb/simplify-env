"""The prompt and the reward wrapper used in training. No GPU needed."""

import pytest

from data.build_pilot import load_fixtures
from env.reward import REWARD_VERSION, r2
from env.validity import check_validity
from eval.score import load_notes
from train.prompt import READERS, instructions, messages
from train.rewards import build_rows, first_notes, make_reward, text_of

NOTES = load_notes("pilot")
FIXTURES = {f["id"]: f for f in load_fixtures()}
GOOD = FIXTURES["pilot-0001:faithful_child"]
SOURCE, SHEET = NOTES["pilot-0001"]


def test_prompt_has_the_note_and_the_reader():
    system, user = messages("THE NOTE", "child")
    assert system["role"] == "system" and user["role"] == "user"
    assert user["content"].endswith("Note:\nTHE NOTE")
    assert READERS["child"] in user["content"]
    assert "THE NOTE" not in instructions("child")


def test_every_reward_level_has_a_reader():
    from env.reward import LEVELS

    assert set(READERS) == set(LEVELS)


def test_text_of():
    assert text_of(" Hello. ") == "Hello."
    assert text_of([{"role": "assistant", "content": "Hello."}]) == "Hello."
    assert text_of("<think>\nplan\n</think>\n\nHello.") == "Hello."
    assert text_of("<think>never finished") == ""


def test_build_rows():
    rows = build_rows(NOTES, ("child", "adult"))
    assert len(rows) == 2 * len(NOTES)
    assert set(rows[0]) == {"prompt", "note_id", "level"}
    assert (rows[0]["note_id"], rows[0]["level"]) == ("pilot-0001", "child")


def test_reward_matches_r2_and_is_logged():
    log = []
    score = make_reward(NOTES, "R2", log)
    completions = [[{"role": "assistant", "content": GOOD["text"]}], "", SOURCE]
    values = score(prompts=None, completions=completions, note_id=["pilot-0001"] * 3, level=["child"] * 3)
    assert values[0] == r2(SOURCE, GOOD["text"], SHEET, "child").value > 0.9
    assert values[1] == 0.0
    assert values[2] == 0.0  # handing the note back is invalid
    assert [entry["tier"] for entry in log] == ["faithful", "invalid", "invalid"]
    assert {entry["version"] for entry in log} == {REWARD_VERSION}


def test_echoing_the_instructions_is_invalid():
    echoed = instructions("child") + " " + GOOD["text"]
    score = make_reward(NOTES, "R2")
    assert score(completions=[echoed], note_id=["pilot-0001"], level=["child"]) == [0.0]
    assert "prompt_echo" in check_validity(echoed, SOURCE, instructions("child")).reasons


def test_other_arms_and_bad_names():
    for arm in ("R0", "R1"):
        (value,) = make_reward(NOTES, arm)(completions=[GOOD["text"]], note_id=["pilot-0001"], level=["child"])
        assert 0.0 < value <= 1.0
    with pytest.raises(ValueError):
        make_reward(NOTES, "R9")


def test_first_notes_takes_them_in_id_order():
    ids = sorted(NOTES)
    assert first_notes(NOTES, None) is NOTES
    assert list(first_notes(dict(reversed(list(NOTES.items()))), 3)) == ids[:3]
    assert len(build_rows(first_notes(NOTES, 3), ("child", "adult"))) == 6
    with pytest.raises(ValueError):
        first_notes(NOTES, len(NOTES) + 1)


def test_every_arm_logs_the_r2_verdict_without_using_it():
    good = next(f for f in load_fixtures() if f["id"] == "pilot-0001:faithful_child")["text"]
    source = NOTES["pilot-0001"][0]
    values, logs = {}, {}
    for arm in ("R1", "R2"):
        logs[arm] = []
        score = make_reward(NOTES, arm, logs[arm])
        values[arm] = score(completions=[good, source], note_id=["pilot-0001"] * 2, level=["child"] * 2)
    # The same R2 verdict is logged under both arms.
    assert [e["r2_tier"] for e in logs["R1"]] == [e["r2_tier"] for e in logs["R2"]] == ["faithful", "invalid"]
    assert "copied" in logs["R1"][1]["r2_issues"]
    # Under R1 the reward is still R1's own value, not R2's.
    from env.reward import r1
    assert values["R1"][0] == r1(source, good, NOTES["pilot-0001"][1]).value
    assert logs["R1"][0]["reward"] == "R1" and logs["R2"][0]["reward"] == "R2"


def test_blocks_count_r2_tiers_under_r1():
    from train.pilot import add_steps, blocks
    good = next(f for f in load_fixtures() if f["id"] == "pilot-0001:faithful_child")["text"]
    log = []
    make_reward(NOTES, "R1", log)(completions=[good, NOTES["pilot-0001"][0]], note_id=["pilot-0001"] * 2, level=["child"] * 2)
    (block,) = blocks(add_steps(log, 2), NOTES, 10)
    assert (block["faithful"], block["invalid"], block["copied"]) == (1, 1, 1)
