"""Assembling one outputs file from several models' samples. No GPU, no git."""

import json

import pytest

from data.build_pilot import load_fixtures
from eval.assemble import LEVELS, assemble
from eval.score import HarnessError, load_notes, score_outputs

NOTES = {"pilot-0001": load_notes("pilot")["pilot-0001"]}
GOOD = next(f["text"] for f in load_fixtures() if f["id"] == "pilot-0001:faithful_child")
OPEN = {"commit": "abc1234", "clean": True, "frozen": True}


def samples(folder, name, texts, levels=LEVELS):
    path = folder / f"{name}.jsonl"
    path.write_text("".join(json.dumps({"note_id": "pilot-0001", "level": level, "samples": texts}) + "\n"
                            for level in levels), encoding="utf-8")
    return path


def build(tmp_path, split="pilot", state=OPEN):
    base = samples(tmp_path, "base", ["I cannot help with that.", GOOD])
    arms = {"R1": samples(tmp_path, "r1", ["Short.", GOOD]), "R2": samples(tmp_path, "r2", [GOOD, "Short."])}
    return assemble(split, base, arms, tmp_path / "out", NOTES, state)


def test_each_arm_gets_its_row(tmp_path):
    record = build(tmp_path)
    rows = {r["id"]: r for r in map(json.loads, (tmp_path / "out" / "outputs.jsonl").read_text().splitlines())}
    assert record["rows"] == len(rows) == 4 * len(LEVELS)
    assert rows["pilot-0001:child:B0"]["text"] == "I cannot help with that."
    assert rows["pilot-0001:child:B2"]["text"] == GOOD            # the best of the group
    assert rows["pilot-0001:child:R1"]["text"] == "Short."         # the first sample, not the best
    assert rows["pilot-0001:child:R2"]["text"] == GOOD
    assert {r["name"] for r in rows.values()} == {f"{arm}_{level}" for arm in ("B0", "B2", "R1", "R2") for level in LEVELS}
    assert set(record["samples_sha256"]) == {"base", "R1", "R2"}
    # The file is in the format the scoring harness reads.
    scored, summary = score_outputs(list(rows.values()), NOTES, "pilot")
    assert summary["R2_child"]["faithful"] == 1 and summary["R1_child"]["faithful"] == 0


def test_a_held_out_split_needs_the_freeze_and_a_clean_tree(tmp_path):
    with pytest.raises(HarnessError, match="protocol-freeze"):
        build(tmp_path, "test_a", OPEN | {"frozen": False})
    with pytest.raises(HarnessError, match="commit your changes"):
        build(tmp_path, "test_a", OPEN | {"clean": False})


def test_nothing_is_overwritten_and_samples_must_cover_the_notes(tmp_path):
    build(tmp_path)
    with pytest.raises(HarnessError, match="already exists"):
        build(tmp_path)
    base = samples(tmp_path, "base", [GOOD])
    half = samples(tmp_path, "half", [GOOD], levels=("child",))
    with pytest.raises(HarnessError, match="do not cover"):
        assemble("pilot", base, {"R2": half}, tmp_path / "other", NOTES, OPEN)
    with pytest.raises(HarnessError, match="unknown arm"):
        assemble("pilot", base, {"R9": base}, tmp_path / "other", NOTES, OPEN)
