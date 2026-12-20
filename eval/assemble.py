"""Put the sampled outputs of several models into one outputs file for eval.score.

    uv run python -m eval.assemble --split test_a --base PATH/samples.jsonl \\
        --arm R1=PATH/samples.jsonl --arm R2=PATH/samples.jsonl --out results/heldout/NAME

The evaluation notebook samples 8 outputs for every note and level from one
model and stores them all. This script turns those files into the rows that
are scored (PROTOCOL.md, "Baselines" and "Procedure"):

    B0  untrained model: the first sample
    B2  untrained model: the sample R2 scores highest
    R1  model trained under R1: the first sample
    R2  model trained under R2: the first sample

A trained model is judged on one try, its first sample, never its best of 8.
B0 and B2 are picked by the same function the baseline notebook uses.

It writes outputs.jsonl and assemble.json into the folder given by --out.
For a held-out split it runs only after the tag protocol-freeze and from a
clean working tree, and it never overwrites: a test set is evaluated once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from env.reward import REWARD_VERSION
from eval.baseline import baseline_rows
from eval.rebuild import read_samples
from eval.score import FREEZE_TAG, HELD_OUT, ROOT, HarnessError, git_state, load_notes
from train.rewards import text_of

LEVELS = ("child", "adult")  # the two trained and evaluated levels
ARMS = ("R1", "R2")


def arm_row(arm: str, note_id: str, level: str, samples: list) -> dict:
    """One trained model's row for one note and level: its first sample."""
    if not samples:
        raise HarnessError(f"no samples for {note_id} at level {level} from arm {arm}")
    return {
        "id": f"{note_id}:{level}:{arm}", "note_id": note_id, "level": level,
        "name": f"{arm}_{level}", "sample": 0, "of": len(samples), "text": text_of(samples[0]),
    }


def assemble(split: str, base: Path, arms: dict[str, Path], out_dir: Path,
             notes: dict | None = None, state: dict | None = None) -> dict:
    """Write the outputs file and its record. Returns the record."""
    state = state or git_state()
    if split in HELD_OUT and not state["frozen"]:
        raise HarnessError(f"{split} is held out; nothing is assembled before the tag {FREEZE_TAG}")
    if split in HELD_OUT and not state["clean"]:
        raise HarnessError(f"{split} is held out; commit your changes before assembling it")
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise HarnessError(f"unknown arm {sorted(unknown)}; choose from {list(ARMS)}")
    outputs_path, record_path = out_dir / "outputs.jsonl", out_dir / "assemble.json"
    for path in (outputs_path, record_path):
        if path.exists():
            raise HarnessError(f"{path} already exists; results are never overwritten")

    notes = notes or load_notes(split)
    wanted = {(note_id, level) for note_id in notes for level in LEVELS}
    raw = {"base": base.read_bytes()} | {arm: path.read_bytes() for arm, path in sorted(arms.items())}
    samples = {name: read_samples(data) for name, data in raw.items()}
    for name, groups in samples.items():
        if set(groups) != wanted:
            raise HarnessError(f"the {name} samples do not cover exactly the {split} notes at levels {LEVELS}")

    rows = []
    for note_id in sorted(notes):
        source, sheet = notes[note_id]
        for level in LEVELS:
            rows += baseline_rows(note_id, level, samples["base"][(note_id, level)], source, sheet)
            rows += [arm_row(arm, note_id, level, samples[arm][(note_id, level)]) for arm in sorted(arms)]

    out_dir.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    outputs_path.write_text(text, encoding="utf-8")
    record = {
        "what": "one outputs file from the stored samples of several models; no model was run",
        "split": split,
        "notes": len(notes),
        "rows": len(rows),
        "samples_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()},
        "reward_version": REWARD_VERSION,
        "repo_commit": state["commit"],
        "clean_tree": state["clean"],
        "after_freeze": state["frozen"],
        "outputs_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "b0": "untrained model, the first sample",
        "b2": "untrained model, the sample R2 scores highest",
        "arms": "each trained model, the first sample",
    }
    record_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--base", required=True, type=Path, help="samples from the untrained model")
    parser.add_argument("--arm", action="append", default=[], help="ARM=PATH, for example R2=run/samples.jsonl")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    arms = {}
    for item in args.arm:
        arm, _, path = item.partition("=")
        arms[arm] = Path(path)
    try:
        record = assemble(args.split, args.base, arms, args.out)
    except HarnessError as error:
        raise SystemExit(f"refused: {error}")
    print(f"{record['rows']} rows for {record['notes']} notes, reward {record['reward_version']}")
    print(f"wrote {args.out / 'outputs.jsonl'}")


if __name__ == "__main__":
    main()
