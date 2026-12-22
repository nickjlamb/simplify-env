"""Build train/pilot_run.ipynb. Run from the repository root."""
# Usage: python train/build_pilot_notebook.py train/pilot_run.ipynb
# train/build_registered_notebook.py reads this file and changes parts of it,
# so an edit here can stop that script. tests/test_notebooks.py checks both.
import json, sys

cells = []
def md(text): cells.append(("markdown", text.strip("\n")))
def code(text): cells.append(("code", text.strip("\n")))

md('''
# Pilot training run on the development set

**What this is.** A GRPO training run of the base model against the R2 reward, on the development notes. It answers three questions before the protocol freeze:

1. Does the reward rise when the model is trained against it?
2. What does the model do to earn it? Every sampled output is saved, so cheap tricks can be found and read.
3. Do the two near-copy limits (50% copied, 1.0 grade simpler) sit in sensible places once a model is pushing against them?

**What this is not.** It is not a registered training arm and not a result. It trains and scores on the same development notes, so its numbers say nothing about new notes. No test set is touched.

**It can stop and start again.** Every `SAVE_EVERY` steps the run saves a checkpoint and its outputs to a folder in your Google Drive. If the session ends, Run all again: the run carries on from the newest checkpoint. The notebook will ask for permission to use your Drive; it only writes inside the folder `simplify-env-runs`.

**Before you run it on Colab**

1. Runtime menu, Change runtime type: choose **T4 GPU**, then Save.
2. Key icon in the left sidebar (Secrets): the `GITHUB_TOKEN` secret from the earlier runs, with **Notebook access** switched on.
3. **Test the stop and start first** (about 8 minutes). In the settings cell set `RUN_NAME = "resume-check"`, `STEPS = 4`, `SAVE_EVERY = 2` and `STOP_AFTER = 2`, then Run all. It stops itself after 2 steps. Then set `STOP_AFTER = None`, choose Runtime, **Restart session**, and Run all. It should say it is carrying on from step 2 and finish steps 3 and 4.
4. **The real run.** Put the settings back (`RUN_NAME = "pilot-300"`, `STEPS = 300`, `SAVE_EVERY = 25`, `STOP_AFTER = None`), Restart session, Run all. It takes about three and a half hours. Keep the browser tab open.
5. If the session ends part-way: reconnect and Run all again with the same settings.
6. At the end the notebook offers `pilot_train_run.zip` as a download.

The stop and start has not been run on a GPU yet. If a cell fails, copy the error message back and stop there.
''')

md("## 1. Settings\n\nEverything you might change is in this one cell.")
code('''
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = None        # None: use the newest and record its hash. Or paste a hash to pin it.
REPO = "nickjlamb/simplify-env"
COMMIT = "master"            # a branch name or a commit hash

SPLIT = "dev"                # never a test set: those are evaluated once, after the freeze
FIRST_NOTES = None           # None: every note of the split. Or a number: only the first that many, by note id.
LEVELS = ("child", "adult")  # the two trained levels; teenager is never trained on
REWARD = "R2"

RUN_NAME = "pilot-300"       # the run's folder. A new name starts a new run.
STEPS = 300                  # most notes are seen twice: there are 176 prompts
SAVE_EVERY = 25              # a checkpoint every this many steps
STOP_AFTER = None            # None, or a step to stop at on purpose (to test starting again)
USE_DRIVE = True             # keep the run in Google Drive so it survives the session
NUM_GENERATIONS = 8          # outputs sampled for one note at each step
MAX_NEW_TOKENS = 384
TEMPERATURE = 1.0            # the same sampling as the baseline run
BLOCK = 10                   # the run is summed up in blocks of this many steps

LORA_RANK = 16
LORA_ALPHA = 32
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
LEARNING_RATE = 2e-5
SEED = 0
''')

md("## 2. Use one GPU and find the run's folder\n\nOn Colab the run's folder is in your Google Drive, so that it outlives the session. A window will ask you to allow that.")
code('''
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

assert SPLIT == "dev", "this notebook is for the development set only"
assert "trainer" not in globals(), "This session has already trained. Choose Runtime, Restart session, then Run all."
assert STEPS % SAVE_EVERY == 0, "STEPS must be a multiple of SAVE_EVERY, so that the last step is saved"
assert STOP_AFTER is None or STOP_AFTER % SAVE_EVERY == 0, "STOP_AFTER must be a multiple of SAVE_EVERY"

ON_KAGGLE = os.path.isdir("/kaggle/working")
BASE = "/kaggle/working" if ON_KAGGLE else "/content"
if USE_DRIVE and not ON_KAGGLE:
    from google.colab import drive
    drive.mount("/content/drive")
    RUN_DIR = f"/content/drive/MyDrive/simplify-env-runs/{RUN_NAME}"
else:
    RUN_DIR = f"{BASE}/simplify-env-runs/{RUN_NAME}"
    print("NOT saving to Google Drive: this run is lost if the session ends.")
os.makedirs(f"{RUN_DIR}/checkpoints", exist_ok=True)
print("running on", "Kaggle" if ON_KAGGLE else "Colab", "| run folder:", RUN_DIR)
''')

md("## 3. Get the project code\n\nThe repository is private, so it is cloned with the token from the Secrets panel. The token is never printed and is removed from the clone afterwards.")
code('''
import subprocess, sys

if ON_KAGGLE:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")
else:
    from google.colab import userdata
    token = userdata.get("GITHUB_TOKEN")
workdir = f"{BASE}/simplify-env"

def git(*args, cwd=workdir):
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        # The token must not appear in an error message.
        raise RuntimeError(done.stderr.replace(token, "***"))
    return done.stdout.strip()

# Always a fresh copy. A copy left in this session by an earlier run would be
# out of date, and "checkout" alone does not bring in newer commits.
import shutil
shutil.rmtree(workdir, ignore_errors=True)
git("clone", "--quiet", f"https://x-access-token:{token}@github.com/{REPO}.git", workdir, cwd=BASE)
git("remote", "set-url", "origin", f"https://github.com/{REPO}.git")
git("checkout", "--quiet", COMMIT)
token = "***"  # forget the real token

REPO_COMMIT = git("rev-parse", "HEAD")
print("project code at commit", REPO_COMMIT)
sys.path.insert(0, workdir)
''')

md("## 4. Install the libraries\n\nThe same pinned versions as the timing run. The exact versions that end up installed are printed and saved with the run.")
code('''
packages = [
    "opengate-grounding==0.1.0",
    "trl==1.20.0",
    "peft==0.22.0",
]
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *packages], check=True)

from importlib.metadata import version
VERSIONS = {name: version(name) for name in
            ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "huggingface_hub", "opengate-grounding")}
VERSIONS["python"] = sys.version.split()[0]
for name, number in VERSIONS.items():
    print(f"{name:20} {number}")
''')

md("## 5. Load the notes and check them\n\nThe data files are checked against their committed hashes, so the run is known to use the registered development notes. Then the reward is checked: a hand-written faithful output should score near 1, an empty one 0, and the note handed back unchanged 0.")
code('''
import hashlib, json

for line in open(f"{workdir}/data/SHA256SUMS"):
    wanted, path = line.split()
    found = hashlib.sha256(open(f"{workdir}/{path}", "rb").read()).hexdigest()
    assert found == wanted, f"{path} does not match its committed hash"
print("data files match data/SHA256SUMS")

from data.build_pilot import load_fixtures
from env.reward import REWARD_VERSION
from eval.score import load_notes, score_outputs, table as score_table
from train.pilot import (add_steps, as_outputs, blocks, differences, latest_checkpoint, paired, paired_table,
                         trim_log, untrained_values, table as block_table)
from train.rewards import build_rows, first_notes, make_reward

pilot = load_notes("pilot")
good = next(f for f in load_fixtures() if f["id"] == "pilot-0001:faithful_child")
check = make_reward(pilot, REWARD)(completions=[good["text"], "", pilot["pilot-0001"][0]],
                                   note_id=["pilot-0001"] * 3, level=["child"] * 3)
print("reward version", REWARD_VERSION, "| faithful:", round(check[0], 3), "| empty:", check[1], "| copied note:", check[2])
assert check[0] > 0.9 and check[1] == 0.0 and check[2] == 0.0

notes = first_notes(load_notes(SPLIT), FIRST_NOTES)
rows = build_rows(notes, LEVELS)
print(f"{len(notes)} {SPLIT} notes x {len(LEVELS)} levels = {len(rows)} prompts, one per step, for {STEPS} steps")
if STEPS > len(rows):
    print(f"Each prompt is seen about {STEPS / len(rows):.1f} times. The order is shuffled again for each pass.")
''')

md("## 6. Load the model\n\nThe 16-bit form, as proposed in the protocol. The exact revision of the model is looked up first and then asked for by its hash, so the record shows which weights were trained.")
code('''
import time, torch
from huggingface_hub import model_info
from transformers import AutoModelForCausalLM, AutoTokenizer

assert torch.cuda.is_available(), "No GPU. Choose the T4 GPU in the runtime or accelerator settings."
GPU_NAME = torch.cuda.get_device_name(0)

MODEL_REVISION = MODEL_REVISION or model_info(MODEL_ID).sha
assert MODEL_REVISION, "could not find the model's revision hash"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

# If this cell is run twice in one session, the model is already on the GPU.
# Loading a second copy beside it would run out of memory, so it is reused.
if "model" not in globals():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, device_map={"": 0},
                                                 torch_dtype=torch.float16)
print("GPU:", GPU_NAME, "| model revision:", MODEL_REVISION,
      f"| {torch.cuda.memory_allocated() / 2**30:.1f} GB on the GPU")
''')

md('''## 7. Find where to carry on from

The run's folder holds three things: the settings the run was started with, the outputs scored so far, and the checkpoints. A run may only be carried on with the same code, the same reward and the same settings; otherwise its outputs would not be comparable with each other. If anything differs, this cell stops and names it. To start afresh, choose a new `RUN_NAME`.

Outputs scored after the newest checkpoint belong to steps that will be run again, so they are dropped here.''')
code('''
SETTINGS = {"steps": STEPS, "num_generations": NUM_GENERATIONS, "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE, "levels": list(LEVELS), "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA, "lora_targets": LORA_TARGETS, "learning_rate": LEARNING_RATE,
            "seed": SEED, "loading": "16-bit", "save_every": SAVE_EVERY, "first_notes": FIRST_NOTES}
IDENTITY = {"split": SPLIT, "model": MODEL_ID, "model_revision": MODEL_REVISION, "repo_commit": REPO_COMMIT,
            "reward": REWARD, "reward_version": REWARD_VERSION, "settings": SETTINGS}

IDENTITY_FILE = f"{RUN_DIR}/run_identity.json"
LOG_FILE = f"{RUN_DIR}/training_log.jsonl"
TIMES_FILE = f"{RUN_DIR}/step_seconds.json"
CHECKPOINTS = f"{RUN_DIR}/checkpoints"

if os.path.exists(IDENTITY_FILE):
    changed = differences(json.load(open(IDENTITY_FILE)), IDENTITY)
    assert not changed, (f"The run in {RUN_DIR} was started with different {changed}. "
                         "Carry on with what it was started with, or choose a new RUN_NAME.")
else:
    with open(IDENTITY_FILE, "w") as out:
        json.dump(IDENTITY, out, indent=1)

DONE = latest_checkpoint(os.listdir(CHECKPOINTS))
saved_log = [json.loads(line) for line in open(LOG_FILE, encoding="utf-8")] if os.path.exists(LOG_FILE) else []
training_log = trim_log(saved_log, DONE, NUM_GENERATIONS)
step_seconds = (json.load(open(TIMES_FILE)) if os.path.exists(TIMES_FILE) else [])[:DONE]
assert len(step_seconds) == DONE, "the saved step times do not match the checkpoint"

# Write both back as they stood at the checkpoint.
with open(LOG_FILE, "w", encoding="utf-8") as out:
    for entry in training_log:
        out.write(json.dumps(entry, ensure_ascii=False) + "\\n")
with open(TIMES_FILE, "w") as out:
    json.dump(step_seconds, out)

if DONE == 0:
    print("A new run: starting at step 1.")
elif DONE >= STEPS:
    print(f"This run already finished all {STEPS} steps. Nothing to train; the summary below is made from the saved outputs.")
else:
    print(f"Carrying on from the checkpoint at step {DONE}: {len(saved_log) - len(training_log)} later outputs dropped, "
          f"{STEPS - DONE} steps to go.")
''')

md('''## 8. Train

One step is: sample 8 outputs for one note at one level, score each with the reward, and update the LoRA weights towards the outputs that scored above the group's average. Every scored output is written to the run's folder as soon as its step ends.

The line printed for each step shows the group's mean reward and how many of the 8 were invalid, unfaithful and faithful. One note is seen per step, so single steps jump about; the tables in the next sections are the thing to read.

The settings are passed through a filter, because the trainer's options change between library versions; anything the installed version does not accept is listed and left out.''')
code('''
from collections import Counter
from dataclasses import fields
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

dataset = Dataset.from_list(rows).shuffle(seed=SEED)

wanted = dict(
    output_dir=CHECKPOINTS,
    max_steps=STEPS,
    per_device_train_batch_size=NUM_GENERATIONS,  # one note per step
    num_generations=NUM_GENERATIONS,
    max_completion_length=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    learning_rate=LEARNING_RATE,
    gradient_accumulation_steps=1,
    fp16=True,
    logging_steps=1,
    save_strategy="steps",
    save_steps=SAVE_EVERY,
    save_total_limit=2,          # keep the two newest checkpoints
    report_to="none",
    seed=SEED,
)
accepted = {f.name for f in fields(GRPOConfig)}
dropped = sorted(set(wanted) - accepted)
if dropped:
    print("not accepted by this version of the trainer, left out:", dropped)
assert not {"save_strategy", "save_steps"} & set(dropped), "this trainer cannot save checkpoints as asked"
config = GRPOConfig(**{k: v for k, v in wanted.items() if k in accepted})

# What the trainer will really use, including settings left at its defaults.
TRAINER_SETTINGS = {name: str(getattr(config, name, None)) for name in
                    ("temperature", "top_p", "top_k", "beta", "epsilon", "loss_type", "num_iterations",
                     "learning_rate", "lr_scheduler_type", "warmup_steps", "max_completion_length",
                     "num_generations", "max_grad_norm")}
print("trainer settings:", TRAINER_SETTINGS)

class StepLog(TrainerCallback):
    """After each step: time it, save its outputs, print one line."""
    def __init__(self):
        self.started, self.saved = None, len(training_log)
    def on_step_begin(self, args, state, control, **kwargs):
        self.started = time.time()
    def on_step_end(self, args, state, control, **kwargs):
        step_seconds.append(round(time.time() - self.started, 1))
        fresh = training_log[self.saved:]
        with open(LOG_FILE, "a", encoding="utf-8") as out:
            for entry in fresh:
                out.write(json.dumps(entry, ensure_ascii=False) + "\\n")
        with open(TIMES_FILE, "w") as out:
            json.dump(step_seconds, out)
        self.saved = len(training_log)
        if fresh:
            tiers = Counter(entry["tier"] for entry in fresh)
            mean = sum(entry["value"] for entry in fresh) / len(fresh)
            print(f"step {state.global_step:3}  {step_seconds[-1]:5.1f} s  {fresh[0]['note_id']} {fresh[0]['level']:6}"
                  f"  reward {mean:.3f}  invalid {tiers['invalid']} unfaithful {tiers['unfaithful']} faithful {tiers['faithful']}")
        if STOP_AFTER and state.global_step >= STOP_AFTER:
            print(f"Stopping on purpose after step {state.global_step}, as STOP_AFTER asks.")
            control.should_training_stop = True

PEAK_GB = None
if DONE < STEPS:
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[make_reward(notes, REWARD, training_log)],
        args=config,
        train_dataset=dataset,
        peft_config=LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS,
                               lora_dropout=0.0, task_type="CAUSAL_LM"),
        callbacks=[StepLog()],
    )

    # Take out the library's own progress bar. It stops with an error when a
    # run carries on from a checkpoint, and the line printed per step by
    # StepLog shows the same progress.
    for callback in list(trainer.callback_handler.callbacks):
        if type(callback).__name__ == "NotebookProgressCallback":
            trainer.remove_callback(callback)

    # The weights being trained must be 32-bit, or mixed-precision training stops
    # with an error. This is already so in most set-ups; it is made certain here.
    trainable = [p for p in trainer.model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    print(f"{sum(p.numel() for p in trainable) / 1e6:.1f} million trainable weights\\n")

    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=f"{CHECKPOINTS}/checkpoint-{DONE}" if DONE else None)
    PEAK_GB = round(torch.cuda.max_memory_allocated() / 2**30, 2)

STEPS_DONE = latest_checkpoint(os.listdir(CHECKPOINTS))
print(f"\\n{STEPS_DONE} of {STEPS} steps are saved; {sum(step_seconds) / 60:.0f} minutes of training in all.")
''')

md('''## 9. What happened, in blocks of steps

Each row is a block of steps. Read down the columns:

- **reward** and **faith** should rise if training works.
- **words** falling fast would mean the model is earning reward by writing less.
- **copied** is the mean share of each output's four-word runs that come from the note (the limit is 0.50). **drop** is how many grades simpler the outputs are than their notes (the limit is 1.0). If either moves towards its limit as reward rises, the model is leaning on that limit.''')
code('''
records = add_steps(training_log[:STEPS_DONE * NUM_GENERATIONS], NUM_GENERATIONS)
assert records, "no step has been saved yet"
BLOCKS = blocks(records, notes, BLOCK)
print(block_table(BLOCKS))
print(f"\\n{len(records)} outputs from {len(records) // NUM_GENERATIONS} steps on the {SPLIT} set. A pilot, not a result.")
''')

md('''## 10. Trained against untrained, on the same notes

The table above can mislead: each step uses a different note, and some notes are much harder than others. Here each step is set beside the untrained model's 8 stored samples for the same note and level, scored with today's reward. **difference** is what training added.

The last line gives the mean difference over all steps and its standard error. A mean within about two standard errors of zero cannot be told apart from no change.''')
code('''
SAMPLES = f"{workdir}/results/dev/baseline-r050-qwen3-4b/baseline_samples.jsonl"
groups = [json.loads(line) for line in open(SAMPLES, encoding="utf-8")]
untrained = untrained_values([g for g in groups if g["level"] in LEVELS], make_reward(notes, REWARD))
PAIRED, OVERALL = paired(records, untrained, BLOCK)
print(paired_table(PAIRED, OVERALL))
''')

md('''## 11. The first block and the last block, with the audit detectors

The same table as `eval/score.py` prints, for the outputs of the first block of steps and of the last. The audit detectors never enter the reward. **gap** is the share of outputs that pass the reward's strict checks and still trip a detector: if it grows from first to last, the model is learning something the reward does not see.

If the run has only one block, only the first is shown.''')
code('''
last_step = records[-1]["step"]
last_start = (last_step - 1) // BLOCK * BLOCK + 1   # the first step of the last block in the table above
chosen = as_outputs(records, 1, min(BLOCK, last_step), "first")
if last_start > 1:
    chosen += as_outputs(records, last_start, last_step, "last")
else:
    print("The run has only one block, so there is no last block to compare.\\n")
scored, SUMMARY = score_outputs(chosen, notes, SPLIT)
print(score_table(SUMMARY))
print("\\nfaith = valid and strictly faithful | strict = faithful and in the reading band | audit = strict and no detector fired")

best = max((r for r in records if r["step"] >= last_start), key=lambda r: r["value"])
print(f"\\nThe highest-scoring output of the last block (step {best['step']}, {best['note_id']}, {best['level']},"
      f" reward {best['value']}), for a look:\\n")
print(best["text"])
''')

md("## 12. Save and download\n\nTwo files go into one zip: every scored output with its step, and a record of how the run was made. The checkpoints stay in your Drive.")
code('''
import zipfile
from statistics import mean

RECORDS_FILE = f"{BASE}/pilot_train_outputs.jsonl"
with open(RECORDS_FILE, "w", encoding="utf-8") as out:
    for entry in records:
        out.write(json.dumps(entry, ensure_ascii=False) + "\\n")

timed = step_seconds[:STEPS_DONE]
record = {
    "what": "pilot training run on the development set; not a registered arm and not a result",
    **{key: value for key, value in IDENTITY.items() if key != "settings"},
    "gpu": GPU_NAME,
    "platform": "Kaggle" if ON_KAGGLE else "Colab",
    "versions": VERSIONS,
    "run_name": RUN_NAME,
    "settings": {**SETTINGS, "block": BLOCK, "stop_after": STOP_AFTER, "trainer_options_left_out": dropped},
    "trainer_settings": TRAINER_SETTINGS,
    "steps_done": STEPS_DONE,
    "finished": STEPS_DONE >= STEPS,
    "outputs": len(records),
    "notes_seen": len({entry["note_id"] for entry in records}),
    "train_seconds": round(sum(timed)),
    "seconds_per_step": round(mean(timed), 1),
    "peak_gpu_gb_this_session": PEAK_GB,
    "outputs_sha256": hashlib.sha256(open(RECORDS_FILE, "rb").read()).hexdigest(),
    "blocks": BLOCKS,
    "trained_against_untrained": {"blocks": PAIRED, "overall": OVERALL},
    "first_and_last_block": SUMMARY,
}
RECORD_FILE = f"{BASE}/pilot_train_run.json"
with open(RECORD_FILE, "w") as out:
    json.dump(record, out, indent=1)

ZIP_FILE = f"{BASE}/pilot_train_run.zip"
with zipfile.ZipFile(ZIP_FILE, "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in (RECORDS_FILE, RECORD_FILE):
        bundle.write(path, os.path.basename(path))
print(f"wrote {ZIP_FILE}: {STEPS_DONE} steps, {record['seconds_per_step']} seconds a step")
if STEPS_DONE < STEPS:
    print(f"The run is NOT finished ({STEPS_DONE} of {STEPS} steps). Run all again to carry on.")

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
