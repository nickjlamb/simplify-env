"""A lock on the frozen reward.

Reward 1.0.0 must give the same scores for as long as the study runs. This
test scores the first stored sample for every development note and level (264
outputs of the untrained model) and the pilot fixtures, and compares a
fingerprint of all three rewards, the tiers and the detectors with the one
recorded when the version was fixed.

If this test fails, the reward, a detector or a word list has changed
behaviour. After the tag `protocol-freeze` that needs a dated entry under
"Deviations" in PROTOCOL.md before the fingerprint may be updated.
"""

import hashlib
import json
from pathlib import Path

from data.build_pilot import load_fixtures
from env.reward import REWARD_VERSION
from eval.score import load_notes, score_row

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "results" / "dev" / "baseline-r050-qwen3-4b" / "baseline_samples.jsonl"
FROZEN = "fe3dd9b49dfc7aa37c532827015287b8eb236da1a1a7baf9c992203e824bb158"


def fingerprint() -> str:
    rows = []
    dev = load_notes("dev")
    for line in SAMPLES.read_text(encoding="utf-8").splitlines():
        group = json.loads(line)
        source, sheet = dev[group["note_id"]]
        row = {"note_id": group["note_id"], "level": group["level"], "text": group["samples"][0]}
        rows.append(score_row(row, source, sheet))
    pilot = load_notes("pilot")
    for fixture in load_fixtures():
        source, sheet = pilot[fixture["note_id"]]
        rows.append(score_row(fixture, source, sheet))
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def test_the_frozen_reward_has_not_moved():
    assert REWARD_VERSION == "1.0.0"
    assert fingerprint() == FROZEN
