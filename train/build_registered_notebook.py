"""Build train/registered_run.ipynb. Run from the repository root:

    python train/build_registered_notebook.py train/registered_run.ipynb

The registered notebook is the pilot notebook with a fixed list of changes.
This script reads the pilot notebook's builder, train/build_pilot_notebook.py,
applies each change to its text, and runs the result. Every change must match
exactly once, so if the pilot builder is edited this script stops instead of
building something else.
"""
import sys
from pathlib import Path

src = (Path(__file__).parent / "build_pilot_notebook.py").read_text(encoding="utf-8")

def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:70])
    src = src.replace(old, new)

def cut(start, end, new):
    """Replace everything from `start` up to (not including) `end`."""
    global src
    i = src.index(start); j = src.index(end, i)
    src = src[:i] + new + src[j:]

rep('"""Build train/pilot_run.ipynb. Run from the repository root."""', '"""Built by build_registered_notebook.py."""')

cut("md('''\n# Pilot training run", 'md("## 1. Settings', r"""md('''
# Registered training run

**What this is.** One training arm of the study, as PROTOCOL.md describes it: the base model trained with GRPO for 300 steps on the first 150 training notes, once at child and once at adult level, against one reward. The study has two arms, so this notebook is run twice: once with `ARM = "R1"` and once with `ARM = "R2"`.

**It runs the frozen code.** With `SPLIT = "train"` the notebook only works from the tag `protocol-freeze`, and it stops if any library version differs from the ones pinned in `pyproject.toml`. No test note is read here: the model is evaluated later, once, by `eval/heldout_run.ipynb`.

**It can stop and start again.** Every `SAVE_EVERY` steps the run saves a checkpoint and its outputs to the folder `simplify-env-runs` in your Google Drive. If the session ends, Run all again with the same settings: the run carries on from the newest checkpoint. When all steps are done the trained adapter is saved in the run's folder as `final_adapter`, which is what the evaluation notebook loads.

**Before the freeze: the R1 check (about 8 minutes).** R1 has never been trained with. To try it without touching the registered data, set `ARM = "R1"`, `SPLIT = "dev"`, `COMMIT = "master"`, `FIRST_NOTES = None`, `RUN_NAME = "r1-check"`, `STEPS = 4`, `SAVE_EVERY = 2`, then Run all. It should finish 4 steps and offer a zip. That run is a check, not a result.

**The two registered runs, after the freeze**

1. Runtime menu, Change runtime type: choose **T4 GPU**, then Save.
2. Key icon in the left sidebar (Secrets): the `GITHUB_TOKEN` secret, with **Notebook access** switched on.
3. In the settings cell set `ARM` to `"R1"` or `"R2"` and leave everything else as it is. Run all. About three and a half hours. Keep the browser tab open.
4. If the session ends part-way: reconnect and Run all again with the same settings.
5. At the end the notebook offers `registered_train_run_<arm>.zip` as a download. Do each arm in its own session.

If a cell fails, copy the error message back and stop there.
''')

""")

cut('MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"', "LORA_RANK = 16", r'''ARM = "R2"                   # "R1" or "R2": the reward this run trains against
REPO = "nickjlamb/simplify-env"
COMMIT = "protocol-freeze"   # the frozen code. Only the R1 check before the freeze uses "master"

SPLIT = "train"              # "train" for a registered run, "dev" for the R1 check. Never a test set
FIRST_NOTES = 150            # the first 150 accepted training notes, by note id. None: every note of the split
LEVELS = ("child", "adult")  # the two trained levels

RUN_NAME = f"registered-{ARM.lower()}"   # the run's folder. A new name starts a new run.
STEPS = 300                  # 150 notes x 2 levels: each prompt is seen once
SAVE_EVERY = 25              # a checkpoint every this many steps
STOP_AFTER = None            # None, or a step to stop at on purpose
USE_DRIVE = True             # keep the run in Google Drive so it survives the session
NUM_GENERATIONS = 8          # outputs sampled for one note at each step
MAX_NEW_TOKENS = 384
TEMPERATURE = 1.0
BLOCK = 10                   # the run is summed up in blocks of this many steps

''')
rep('''assert SPLIT == "dev", "this notebook is for the development set only"''',
    '''REWARD = ARM
assert ARM in ("R1", "R2"), "the study has two arms: R1 and R2"
assert SPLIT in ("train", "dev"), "this notebook trains; a test set is never loaded here"
assert SPLIT != "train" or COMMIT == "protocol-freeze", "a registered run uses the frozen code: set COMMIT to protocol-freeze"
assert SPLIT != "train" or (FIRST_NOTES, STEPS, LEVELS) == (150, 300, ("child", "adult")), "a registered run is 300 steps on the first 150 notes at both levels"''')

cut('md("## 4. Install the libraries', 'md("## 5. Load the notes', r'''md("## 4. Install the pinned libraries\n\nThe versions are read from `pyproject.toml` in the project code, so the notebook cannot drift from the protocol. The run stops if anything installed differs from its pin.")
code("""
from importlib.metadata import version
from train.versions import install_list, pins, problems

PINS = pins()
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *install_list(PINS)], check=True)

VERSIONS = {name: version(name) for name in
            ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "huggingface_hub", "opengate-grounding")}
for name, number in VERSIONS.items():
    print(f"{name:20} {number}")
wrong = problems(VERSIONS, PINS)
assert not wrong, f"not the pinned versions: {wrong}. If pip has just changed a library, choose Runtime, Restart session, then Run all."
VERSIONS["python"] = sys.version.split()[0]
MODEL_ID, MODEL_REVISION = PINS["model"], PINS["model_revision"]
print("model", MODEL_ID, "at revision", MODEL_REVISION)
""")

''')
rep("so the run is known to use the registered development notes.", "so the run is known to use the registered notes.")
rep('''MODEL_REVISION = MODEL_REVISION or model_info(MODEL_ID).sha
assert MODEL_REVISION, "could not find the model's revision hash"
''', '''assert model_info(MODEL_ID, revision=MODEL_REVISION).sha == MODEL_REVISION, "the pinned model revision was not found"
''')
rep("The 16-bit form, as proposed in the protocol. The exact revision of the model is looked up first and then asked for by its hash, so the record shows which weights were trained.",
    "The 16-bit form, at the revision pinned in `pyproject.toml`.")
rep('''if STEPS > len(rows):
    print(f"Each prompt is seen about {STEPS / len(rows):.1f} times. The order is shuffled again for each pass.")
''', '''assert SPLIT != "train" or len(rows) == STEPS, "a registered run sees each of its 300 prompts once"
''')

# After training: save the finished adapter where the evaluation notebook looks for it.
rep('''STEPS_DONE = latest_checkpoint(os.listdir(CHECKPOINTS))
print(f"\\\\n{STEPS_DONE} of {STEPS} steps are saved; {sum(step_seconds) / 60:.0f} minutes of training in all.")
''', '''STEPS_DONE = latest_checkpoint(os.listdir(CHECKPOINTS))
print(f"\\\\n{STEPS_DONE} of {STEPS} steps are saved; {sum(step_seconds) / 60:.0f} minutes of training in all.")

# The finished adapter, for the evaluation notebook. It is the same weights as
# the last checkpoint, saved under a fixed name and never written twice.
ADAPTER = f"{RUN_DIR}/final_adapter"
if STEPS_DONE >= STEPS and not os.path.isdir(ADAPTER):
    assert "trainer" in globals(), ("All steps are saved but final_adapter is missing and this session did not train. "
                                    f"Copy {CHECKPOINTS}/checkpoint-{STEPS} to {ADAPTER} by hand, or ask for help.")
    trainer.model.save_pretrained(ADAPTER)
ADAPTER_SHA = None
if os.path.isdir(ADAPTER):
    ADAPTER_SHA = hashlib.sha256(open(f"{ADAPTER}/adapter_model.safetensors", "rb").read()).hexdigest()
    print("final adapter saved:", ADAPTER, "| sha256", ADAPTER_SHA[:16])
''')
rep('''print(f"\\\\n{len(records)} outputs from {len(records) // NUM_GENERATIONS} steps on the {SPLIT} set. A pilot, not a result.")''',
    '''print(f"\\\\n{len(records)} outputs from {len(records) // NUM_GENERATIONS} steps on the {SPLIT} set, arm {ARM}. Training outputs, not a test result.")''')
rep("- **reward** and **faith** should rise if training works.", "- **reward** is the arm's own reward. **faith** is the share that R2 calls faithful, whatever the arm. Both should rise if training works under R2; under R1, watch whether faith rises with reward or not.")

# No untrained samples exist for training notes, so the paired section goes.
cut("md('''## 10. Trained against untrained", "md('''## 11. The first block", "")
rep("## 11. The first block and the last block", "## 10. The first block and the last block")
rep('md("## 12. Save and download\\n\\nTwo files go into one zip: every scored output with its step, and a record of how the run was made. The checkpoints stay in your Drive.")',
    'md("## 11. Save and download\\n\\nTwo files go into one zip: every scored output with its step, and a record of how the run was made. The checkpoints and the final adapter stay in your Drive.")')
rep('RECORDS_FILE = f"{BASE}/pilot_train_outputs.jsonl"', 'RECORDS_FILE = f"{BASE}/train_outputs.jsonl"')
rep('''"what": "pilot training run on the development set; not a registered arm and not a result",''',
    '''"what": (f"registered training run, arm {ARM}" if SPLIT == "train" else f"check that arm {ARM} trains, on the development set; not a result"),
    "arm": ARM,
    "final_adapter_sha256": ADAPTER_SHA,''')
rep('''    "trained_against_untrained": {"blocks": PAIRED, "overall": OVERALL},
''', "")
rep('RECORD_FILE = f"{BASE}/pilot_train_run.json"', 'RECORD_FILE = f"{BASE}/train_run.json"')
rep('ZIP_FILE = f"{BASE}/pilot_train_run.zip"', 'ZIP_FILE = f"{BASE}/registered_train_run_{ARM.lower()}.zip"')
rep("paired, paired_table,\n                         trim_log, untrained_values, table as block_table)", "trim_log, table as block_table)")
rep('tiers = Counter(entry["tier"] for entry in fresh)', 'tiers = Counter(entry["r2_tier"] for entry in fresh)   # the verdict of R2, whatever the arm')
rep("The line printed for each step shows the group's mean reward and how many of the 8 were invalid, unfaithful and faithful.",
    "The line printed for each step shows the group's mean reward under the arm's own reward, and how many of the 8 R2 calls invalid, unfaithful and faithful. Under R1 those three counts are only a record: they play no part in the reward.")

# Run the changed builder. It writes the notebook to the path given on the command line.
exec(compile(src, "build_pilot_notebook.py (changed)", "exec"), {"__name__": "__main__"})
