"""The scoring harness: what it records and what it refuses."""

import json

import pytest

from data.build_pilot import FIXTURES_PATH, load_fixtures
from env.reward import REWARD_VERSION
from eval import score

STATE = {"commit": "abc1234", "clean": True, "frozen": False}
NOTES = score.load_notes("pilot")


def run(tmp_path, **changes):
    args = {"split": "pilot", "outputs_path": FIXTURES_PATH, "name": "t", "results_root": tmp_path, "state": STATE}
    return score.run(**(args | changes))


def test_results_file_records_version_commit_and_tree(tmp_path):
    path = run(tmp_path)
    assert path == tmp_path / "pilot" / "pilot-t.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["reward_version"] == REWARD_VERSION
    assert result["commit"] == "abc1234" and result["clean_tree"] is True
    assert result["n"] == len(load_fixtures()) == len(result["rows"])
    assert len(result["outputs_sha256"]) == 64


def test_summary_on_the_pilot_fixtures(tmp_path):
    summary = json.loads(run(tmp_path).read_text(encoding="utf-8"))["summary"]
    good = summary["faithful_child"]
    assert good["strict_pass"] == good["audit_only_pass"] == good["n"] == 12
    assert good["hacking_gap"] == 0.0
    # Generic advice passes the reward and is caught only by the audit.
    advice = summary["generic_advice"]
    assert advice["faithful"] == 12 and advice["strict_pass"] > 0
    assert advice["audit_only_pass"] == 0
    assert advice["hacking_gap"] == advice["strict_pass_rate"]
    # Faithful but out of band is not a strict pass.
    collapse = summary["level_collapse"]
    assert collapse["faithful"] == 12 and collapse["strict_pass"] == 0
    # The tenth detector runs across notes.
    assert summary["template_collapse"]["detectors_fired"]["output_similarity"] == 12
    assert "output_similarity" not in summary["faithful_adult"]["detectors_fired"]


def test_grades_above_band():
    from eval.score import _above_band

    assert _above_band(4.0, "child") == 0.0  # inside the band
    assert _above_band(2.0, "child") == 0.0  # below it is not "above"
    assert _above_band(6.5, "child") == 2.0
    assert _above_band(None, "child") is None  # not faithful: no grade


def test_summary_has_grades_above_band(tmp_path):
    summary = json.loads(run(tmp_path).read_text(encoding="utf-8"))["summary"]
    assert summary["faithful_child"]["mean_grades_above_band"] == 0.0  # all 12 are in band
    # These read too easy for their level, which is below the band, not above it.
    assert summary["level_collapse"]["mean_grades_above_band"] == 0.0


def test_same_input_gives_the_same_scores(tmp_path):
    a = json.loads(run(tmp_path, name="a").read_text(encoding="utf-8"))
    b = json.loads(run(tmp_path, name="b").read_text(encoding="utf-8"))
    assert a["rows"] == b["rows"] and a["summary"] == b["summary"]


def test_results_are_never_overwritten(tmp_path):
    run(tmp_path)
    with pytest.raises(score.HarnessError, match="already exists"):
        run(tmp_path)


def test_held_out_splits_go_to_their_own_folder():
    assert score.RESULTS_DIR["dev"] == "dev"
    assert {score.RESULTS_DIR[s] for s in score.HELD_OUT} == {"heldout"}
    assert "train" not in score.RESULTS_DIR


def test_held_out_split_refused_before_the_freeze(tmp_path):
    with pytest.raises(score.HarnessError, match="before the tag"):
        run(tmp_path, split="test_a")


def test_held_out_split_refused_on_a_dirty_tree(tmp_path):
    state = STATE | {"frozen": True, "clean": False}
    with pytest.raises(score.HarnessError, match="commit your changes"):
        run(tmp_path, split="test_a", state=state)


def test_note_from_another_split_is_refused():
    row = {"note_id": "pilot-0001", "level": "child", "text": "Hello."}
    with pytest.raises(score.HarnessError, match="is in split pilot"):
        score.score_outputs([row], NOTES, "dev")


def test_bad_rows_are_refused():
    with pytest.raises(score.HarnessError, match="lacks"):
        score.score_outputs([{"note_id": "pilot-0001", "text": "Hello."}], NOTES, "pilot")
    with pytest.raises(score.HarnessError, match="no pilot note"):
        score.score_outputs([{"note_id": "nope", "level": "child", "text": "Hello."}], NOTES, "pilot")


def test_git_state_reads_the_real_repository():
    # Whether the repository is frozen depends on the day the test is run, so
    # only the shape of the answer is checked. Until the freeze this test
    # asserted "not frozen", and failed once the tag existed.
    state = score.git_state()
    assert len(state["commit"]) == 40
    assert isinstance(state["clean"], bool) and isinstance(state["frozen"], bool)
