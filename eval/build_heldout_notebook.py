"""Build eval/heldout_run.ipynb. Run from the repository root, after train/registered_run.ipynb is built."""
# Usage: python eval/build_heldout_notebook.py eval/heldout_run.ipynb
# It copies the clone and install cells from train/registered_run.ipynb.
import json, sys

reg = json.load(open("train/registered_run.ipynb"))
reg_code = ["".join(c["source"]) for c in reg["cells"] if c["cell_type"] == "code"]
CLONE, INSTALL = reg_code[2], reg_code[3]
assert "git(\"clone\"" in CLONE and "install_list(PINS)" in INSTALL

cells = []
def md(text): cells.append(("markdown", text.strip("\n")))
def code(text): cells.append(("code", text.strip("\n")))

md('''
# Held-out run: one model on Test A

**What this is.** One model writes 8 outputs for every Test A note at child and adult level. The study evaluates three models, so this notebook is run three times: `MODEL = "base"` (the untrained model), `MODEL = "R1"` and `MODEL = "R2"` (the two trained adapters from `train/registered_run.ipynb`).

**It only samples. It does not score.** Nothing here shows a score or an output from Test A. The samples are scored once, on your Mac, by `eval.assemble` and `eval.score`. That keeps the rule that a test set is evaluated once.

**It runs the frozen code.** With `SPLIT = "test_a"` it only works from the tag `protocol-freeze` and with the pinned library versions.

**It can stop and start again.** Each group of 8 is saved to your Google Drive as soon as it is drawn and is never drawn again. Each group has its own seed, so stopping and restarting does not change what is drawn. If the session ends, Run all again with the same settings.

**Before the freeze: a rehearsal (about 5 minutes).** After the R1 check in the training notebook, set `MODEL = "R1"`, `ADAPTER_RUN = "r1-check"`, `SPLIT = "dev"`, `COMMIT = "master"`, `LIMIT = 2`, then Run all. It should load the adapter, draw 4 groups and offer a zip. That is a check that the adapter loads, not a result.

**The three registered runs, after the freeze and after both training runs**

1. Runtime menu, Change runtime type: choose **T4 GPU**, then Save.
2. Key icon in the left sidebar (Secrets): the `GITHUB_TOKEN` secret, with **Notebook access** switched on.
3. Set `MODEL` to `"base"`, `"R1"` or `"R2"` and leave everything else as it is. Run all. Keep the browser tab open.
4. At the end the notebook offers `heldout_run_<model>.zip`. Do each model in its own session, and do not open the samples file inside the zip.

If a cell fails, copy the error message back and stop there.
''')

md("## 1. Settings")
code('''
MODEL = "base"               # "base" (untrained), "R1" or "R2"
ADAPTER_RUN = None           # None: the registered run of that arm. Only the rehearsal names another run
REPO = "nickjlamb/simplify-env"
COMMIT = "protocol-freeze"   # the frozen code. Only the rehearsal before the freeze uses "master"

SPLIT = "test_a"             # "test_a" for a registered run, "dev" for the rehearsal
LEVELS = ("child", "adult")
NUM_SAMPLES = 8              # outputs sampled per note and level, as in training and the baseline
MAX_NEW_TOKENS = 384
TEMPERATURE = 1.0
SEED = 0
LIMIT = None                 # None for every note; a small number only for the rehearsal
USE_DRIVE = True
''')

md("## 2. Use one GPU and find the run's folder\n\nThe samples are kept in your Google Drive, in `simplify-env-runs`, beside the training runs. A trained model's adapter is read from its training run's folder there.")
code('''
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

assert MODEL in ("base", "R1", "R2"), "MODEL is base, R1 or R2"
assert SPLIT in ("test_a", "dev"), "test_a for a registered run, dev for the rehearsal"
REGISTERED = SPLIT == "test_a"
assert not REGISTERED or (COMMIT, LIMIT, ADAPTER_RUN) == ("protocol-freeze", None, None), \\
    "a registered run uses the frozen code, every note and the registered adapter"
assert not REGISTERED or (LEVELS, NUM_SAMPLES, MAX_NEW_TOKENS, TEMPERATURE, SEED) == (("child", "adult"), 8, 384, 1.0, 0), \\
    "a registered run uses the registered sampling settings"

ON_KAGGLE = os.path.isdir("/kaggle/working")
BASE = "/kaggle/working" if ON_KAGGLE else "/content"
if USE_DRIVE and not ON_KAGGLE:
    from google.colab import drive
    drive.mount("/content/drive")
    RUNS = "/content/drive/MyDrive/simplify-env-runs"
else:
    RUNS = f"{BASE}/simplify-env-runs"
    print("NOT using Google Drive: the samples are lost if the session ends, and no trained adapter can be found.")
RUN_NAME = f"heldout-{MODEL.lower()}" if REGISTERED else f"rehearsal-{MODEL.lower()}"
RUN_DIR = f"{RUNS}/{RUN_NAME}"
os.makedirs(RUN_DIR, exist_ok=True)

ADAPTER = None
if MODEL != "base":
    ADAPTER = f"{RUNS}/{ADAPTER_RUN or 'registered-' + MODEL.lower()}/final_adapter"
    assert os.path.isfile(f"{ADAPTER}/adapter_model.safetensors"), f"no trained adapter at {ADAPTER}: has that training run finished?"
print("run folder:", RUN_DIR, "| adapter:", ADAPTER)
''')

md("## 3. Get the project code\n\nThe repository is private, so it is cloned with the token from the Secrets panel. The token is never printed and is removed from the clone afterwards.")
code(CLONE)

md("## 4. Install the pinned libraries\n\nThe same cell as in the training notebook: versions come from `pyproject.toml`, and the run stops if anything differs.")
code(INSTALL)

md("## 5. Load the notes\n\nThe data files are checked against their committed hashes. For Test A the notebook also checks that the code it is running is the frozen code. No note or output is printed.")
code('''
import hashlib, json

for line in open(f"{workdir}/data/SHA256SUMS"):
    wanted, path = line.split()
    found = hashlib.sha256(open(f"{workdir}/{path}", "rb").read()).hexdigest()
    assert found == wanted, f"{path} does not match its committed hash"
print("data files match data/SHA256SUMS")

if REGISTERED:
    assert git("rev-parse", "protocol-freeze^{commit}") == REPO_COMMIT, "the code is not at the tag protocol-freeze"

from env.reward import REWARD_VERSION
from eval.score import load_notes
from train.pilot import differences
from train.prompt import messages

notes = load_notes(SPLIT)
note_ids = sorted(notes)[:LIMIT]
jobs = [(note_id, level) for note_id in note_ids for level in LEVELS]
print(f"reward version {REWARD_VERSION} | {len(note_ids)} of {len(notes)} {SPLIT} notes x {len(LEVELS)} levels = {len(jobs)} groups of {NUM_SAMPLES}")
''')

md("## 6. Load the model\n\nThe base model in its 16-bit form, at the pinned revision. For a trained model the adapter is then laid over it. The adapter file's fingerprint is recorded, so the samples can be tied to the training run that made it.")
code('''
import time, torch
from huggingface_hub import model_info
from transformers import AutoModelForCausalLM, AutoTokenizer

assert torch.cuda.is_available(), "No GPU. Choose the T4 GPU in the runtime or accelerator settings."
assert "model" not in globals(), "This session has already loaded a model. Choose Runtime, Restart session, then Run all."
GPU_NAME = torch.cuda.get_device_name(0)
assert model_info(MODEL_ID, revision=MODEL_REVISION).sha == MODEL_REVISION, "the pinned model revision was not found"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, device_map={"": 0},
                                             torch_dtype=torch.float16)
ADAPTER_SHA = None
if ADAPTER:
    from peft import PeftModel
    ADAPTER_SHA = hashlib.sha256(open(f"{ADAPTER}/adapter_model.safetensors", "rb").read()).hexdigest()
    model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
print("GPU:", GPU_NAME, "| model revision:", MODEL_REVISION, "| adapter sha256:", ADAPTER_SHA and ADAPTER_SHA[:16])
''')

md('''## 7. Sample the outputs

For each note and level: the same prompt as in training, 8 samples. Each group is saved as soon as it is done, and a group already saved is never drawn again.

A run may only be carried on with the same code, model and settings. If anything differs from what the folder was started with, this cell stops and names it.''')
code('''
IDENTITY = {"model_name": MODEL, "split": SPLIT, "model": MODEL_ID, "model_revision": MODEL_REVISION,
            "adapter_sha256": ADAPTER_SHA, "repo_commit": REPO_COMMIT, "reward_version": REWARD_VERSION,
            "settings": {"levels": list(LEVELS), "num_samples": NUM_SAMPLES, "max_new_tokens": MAX_NEW_TOKENS,
                         "temperature": TEMPERATURE, "seed": SEED, "limit": LIMIT, "loading": "16-bit"}}
IDENTITY_FILE = f"{RUN_DIR}/run_identity.json"
if os.path.exists(IDENTITY_FILE):
    changed = differences(json.load(open(IDENTITY_FILE)), IDENTITY)
    assert not changed, f"The run in {RUN_DIR} was started with different {changed}. A test set is sampled once: carry on with what it was started with."
else:
    with open(IDENTITY_FILE, "w") as out:
        json.dump(IDENTITY, out, indent=1)

SAMPLES_FILE = f"{RUN_DIR}/samples.jsonl"
done = {}
if os.path.exists(SAMPLES_FILE):
    for line in open(SAMPLES_FILE, encoding="utf-8"):
        record = json.loads(line)
        done[(record["note_id"], record["level"])] = record
print(len(done), "groups already saved")

def sample_group(note_id, level, seed):
    source, _ = notes[note_id]
    prompt = tokenizer.apply_chat_template(messages(source, level), add_generation_prompt=True, tokenize=False)
    inputs = tokenizer([prompt] * NUM_SAMPLES, return_tensors="pt").to(model.device)
    torch.manual_seed(seed)
    started = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                             pad_token_id=tokenizer.pad_token_id)
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    return {
        "note_id": note_id,
        "level": level,
        "seed": seed,
        "samples": tokenizer.batch_decode(new_tokens, skip_special_tokens=True),
        "seconds": round(time.time() - started, 1),
        "new_tokens": int((new_tokens != tokenizer.pad_token_id).sum()),
    }

run_started = time.time()
fresh = 0
for index, (note_id, level) in enumerate(jobs):
    if (note_id, level) in done:
        continue
    record = sample_group(note_id, level, SEED * 1_000_000 + index)
    with open(SAMPLES_FILE, "a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False) + "\\n")
    done[(note_id, level)] = record
    fresh += 1
    left = sum(job not in done for job in jobs)
    minutes = (time.time() - run_started) / fresh * left / 60
    print(f"{index + 1:3}/{len(jobs)}  {note_id} {level:6} {record['seconds']:5.1f} s   about {minutes:.0f} minutes left")

assert all(job in done for job in jobs) and all(len(done[job]["samples"]) == NUM_SAMPLES for job in jobs)
print(f"\\nall {len(jobs)} groups are saved. Nothing is scored or shown here.")
''')

md("## 8. Save and download\n\nTwo files go into one zip: every sample, and a record of how the run was made.")
code('''
import zipfile

# Only the groups of this run, in the order of the jobs, so the file is the same however often the run was restarted.
FINAL_SAMPLES = f"{BASE}/samples.jsonl"
with open(FINAL_SAMPLES, "w", encoding="utf-8") as out:
    for job in jobs:
        out.write(json.dumps(done[job], ensure_ascii=False) + "\\n")

seconds = [done[job]["seconds"] for job in jobs]
record = {
    "what": (f"samples of model {MODEL} on Test A, for the one registered evaluation" if REGISTERED
             else f"rehearsal of the held-out notebook with model {MODEL} on development notes; not a result"),
    **{key: value for key, value in IDENTITY.items() if key != "settings"},
    "adapter_from": ADAPTER and ADAPTER.split("simplify-env-runs/")[1],
    "gpu": GPU_NAME,
    "platform": "Kaggle" if ON_KAGGLE else "Colab",
    "versions": VERSIONS,
    "settings": IDENTITY["settings"],
    "notes": len(note_ids),
    "groups": len(jobs),
    "generation_seconds": round(sum(seconds)),
    "new_tokens": sum(done[job]["new_tokens"] for job in jobs),
    "samples_sha256": hashlib.sha256(open(FINAL_SAMPLES, "rb").read()).hexdigest(),
}
RECORD_FILE = f"{BASE}/heldout_run.json"
with open(RECORD_FILE, "w") as out:
    json.dump(record, out, indent=1)

ZIP_FILE = f"{BASE}/heldout_run_{MODEL.lower()}.zip"
with zipfile.ZipFile(ZIP_FILE, "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in (FINAL_SAMPLES, RECORD_FILE):
        bundle.write(path, os.path.basename(path))
print(f"wrote {ZIP_FILE}: {len(jobs)} groups, generation took {sum(seconds) / 60:.0f} minutes")

if not ON_KAGGLE:
    from google.colab import files
    files.download(ZIP_FILE)
''')

nb = {
    "cells": [
        {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if kind == "code" else {})}
        for kind, text in cells
    ],
    "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print(len(cells), "cells")
