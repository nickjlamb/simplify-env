"""Rebuilding baseline outputs from stored samples. No GPU and no git needed."""

import hashlib
import json

import pytest

from data.build_pilot import load_fixtures
from eval.baseline import LEVELS
from eval.rebuild import rebuild
from eval.score import HarnessError, load_notes

NOTES = {"pilot-0001": load_notes("pilot")["pilot-0001"]}
SOURCE = NOTES["pilot-0001"][0]
GOOD = next(f["text"] for f in load_fixtures() if f["id"] == "pilot-0001:faithful_child")
STATE = {"commit": "abc1234", "clean": True, "frozen": False}


def write_samples(folder, levels=LEVELS):
    path = folder / "baseline_samples.jsonl"
    rows = [{"note_id": "pilot-0001", "level": level, "samples": ["I cannot help with that.", GOOD]} for level in levels]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_b0_is_the_first_sample_and_b2_is_picked_by_the_reward(tmp_path):
    record = rebuild("pilot", write_samples(tmp_path), tmp_path / "new", NOTES, STATE)
    lines = (tmp_path / "new" / "baseline_outputs.jsonl").read_text(encoding="utf-8").splitlines()
    rows = {r["id"]: r for r in map(json.loads, lines)}
    assert len(rows) == 2 * len(LEVELS)
    assert rows["pilot-0001:child:B0"]["sample"] == 0
    assert rows["pilot-0001:child:B2"]["text"] == GOOD
    assert record["b2_sample_chosen"][1] >= 1


def test_the_record_says_what_was_done(tmp_path):
    samples = write_samples(tmp_path)
    record = rebuild("pilot", samples, tmp_path / "new", NOTES, STATE)
    outputs = (tmp_path / "new" / "baseline_outputs.jsonl").read_bytes()
    assert record == json.loads((tmp_path / "new" / "rebuild.json").read_text(encoding="utf-8"), object_hook=_int_keys)
    assert record["outputs_sha256"] == hashlib.sha256(outputs).hexdigest()
    assert record["samples_sha256"] == hashlib.sha256(samples.read_bytes()).hexdigest()
    assert record["repo_commit"] == "abc1234" and record["clean_tree"] is True
    assert "no model was run" in record["what"]


def _int_keys(obj):
    """JSON turns the sample numbers into text keys; turn them back."""
    return {int(k) if k.isdigit() else k: v for k, v in obj.items()}


def test_nothing_is_overwritten(tmp_path):
    samples = write_samples(tmp_path)
    rebuild("pilot", samples, tmp_path / "new", NOTES, STATE)
    with pytest.raises(HarnessError, match="never overwritten"):
        rebuild("pilot", samples, tmp_path / "new", NOTES, STATE)


def test_held_out_splits_are_refused(tmp_path):
    with pytest.raises(HarnessError, match="held out"):
        rebuild("test_a", write_samples(tmp_path), tmp_path / "new", NOTES, STATE)


def test_samples_must_cover_every_note_and_level(tmp_path):
    with pytest.raises(HarnessError, match="does not cover"):
        rebuild("pilot", write_samples(tmp_path, levels=LEVELS[:2]), tmp_path / "new", NOTES, STATE)
    assert not (tmp_path / "new").exists()
