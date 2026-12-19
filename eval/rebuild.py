"""Rebuild a baseline outputs file from stored samples. No model is run.

    uv run python -m eval.rebuild --split dev --samples results/dev/RUN/baseline_samples.jsonl --out results/dev/NEW

The baseline notebook stores every sample it drew (8 per note and level).
B2 is "the best of the group under R2", so when the reward changes, the best
sample can change too. This script picks B0 and B2 again from the stored
samples with the current reward, using the same function as the notebook
(eval/baseline.py). B0 is the first sample, so it never changes.

It writes two files into the folder given by --out:

    baseline_outputs.jsonl   rows in the format eval/score.py reads
    rebuild.json             what was done: samples file and its hash, reward
                             version, commit, hash of the new outputs file

Then score the new outputs file with eval.score as usual.

Held-out splits are refused. A test set is evaluated once, so its baseline
must not be picked again under a later reward.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from env.reward import REWARD_VERSION
from eval.baseline import LEVELS, baseline_rows
from eval.score import HELD_OUT, RESULTS_DIR, ROOT, HarnessError, git_state, load_notes


def read_samples(raw: bytes) -> dict[tuple[str, str], list]:
    """The samples file as {(note_id, level): samples}."""
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return {(row["note_id"], row["level"]): row["samples"] for row in rows}


def rebuild(split: str, samples_path: Path, out_dir: Path, notes: dict | None = None, state: dict | None = None) -> dict:
    """Write the outputs file and its record. Returns the record."""
    if split in HELD_OUT:
        raise HarnessError(f"{split} is held out; its baseline is not picked again")
    outputs_path = out_dir / "baseline_outputs.jsonl"
    record_path = out_dir / "rebuild.json"
    for path in (outputs_path, record_path):
        if path.exists():
            raise HarnessError(f"{path} already exists; results are never overwritten")

    raw = samples_path.read_bytes()
    samples = read_samples(raw)
    notes = notes or load_notes(split)
    wanted = {(note_id, level) for note_id in notes for level in LEVELS}
    if set(samples) != wanted:
        raise HarnessError(f"the samples file does not cover exactly the {split} notes at every level")

    rows = []
    for note_id in sorted(notes):
        source, sheet = notes[note_id]
        for level in LEVELS:
            rows += baseline_rows(note_id, level, samples[(note_id, level)], source, sheet)

    out_dir.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    outputs_path.write_text(text, encoding="utf-8")

    state = state or git_state()
    try:
        samples_name = str(samples_path.resolve().relative_to(ROOT))
    except ValueError:  # the samples file is outside the repository
        samples_name = samples_path.name
    record = {
        "what": "baseline outputs rebuilt from stored samples under the current reward; no model was run",
        "split": split,
        "samples_from": samples_name,
        "samples_sha256": hashlib.sha256(raw).hexdigest(),
        "reward_version": REWARD_VERSION,
        "repo_commit": state["commit"],
        "clean_tree": state["clean"],
        "outputs_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "b0": "the first sample of each group",
        "b2": "the sample R2 scores highest, picked again under this reward",
        "b2_sample_chosen": dict(sorted(Counter(r["sample"] for r in rows if r["name"].startswith("B2")).items())),
    }
    record_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", required=True, choices=sorted(RESULTS_DIR))
    parser.add_argument("--samples", required=True, type=Path, help="baseline_samples.jsonl from a baseline run")
    parser.add_argument("--out", required=True, type=Path, help="a new folder for the rebuilt files")
    args = parser.parse_args()
    try:
        record = rebuild(args.split, args.samples, args.out)
    except HarnessError as error:
        raise SystemExit(f"refused: {error}")
    tree = "clean" if record["clean_tree"] else "NOT clean"
    print(f"reward {record['reward_version']}, commit {record['repo_commit'][:7]}, working tree {tree}")
    print(f"B2 sample chosen: {record['b2_sample_chosen']}")
    print(f"wrote {args.out / 'baseline_outputs.jsonl'} and {args.out / 'rebuild.json'}")


if __name__ == "__main__":
    main()
