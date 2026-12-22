# simplify-env

**A reinforcement-learning environment for faithful medical-text simplification, and a pre-registered study of how a model games its reward.**

[![tests](https://github.com/nickjlamb/simplify-env/actions/workflows/tests.yml/badge.svg)](https://github.com/nickjlamb/simplify-env/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![licence](https://img.shields.io/badge/licence-MIT-green)
![protocol](https://img.shields.io/badge/protocol-frozen-8a2be2)
![reward](https://img.shields.io/badge/reward-1.0.0-informational)
![data](https://img.shields.io/badge/data-synthetic%20only-lightgrey)

A language model rewrites a synthetic clinical note for a child or an adult
reader. A programmatic reward scores the rewrite: easy to read is worth
nothing unless every dose, term and instruction survives. A small open model
is then trained against that reward with LoRA and GRPO, and the study reports
how much it improves and which cheap tricks it finds.

> **This is not a medical device.** It is a research environment, inspired by
> Patiently AI and separate from it. No model here serves patients or has
> been clinically validated, and no clinical benefit is claimed. All data are
> synthetic.

## Status

| | |
|---|---|
| Protocol | Frozen on 20 December 2026 at the tag [`protocol-freeze`](PROTOCOL.md) |
| Reward | Version 1.0.0, held in place by a fingerprint test |
| Registered training runs | Both done (R1 and R2, 21 December 2026). Records in `results/train/` |
| Held-out results | **Reported.** Test A was scored once on 22 December 2026. See [`RESULTS.md`](RESULTS.md) |
| Hand audit | 40 outputs labelled blind, unblinded after the labels were committed |

Held-out results are in `results/heldout/` and development measurements in
`results/dev/`. The two are never combined.

## In plain words

**What the project was.** Medical notes are hard to read. A computer model
can rewrite one in plain words, but there is a risk: in making it simpler, it
may quietly drop a dose, change an instruction or add something that was
never there.

This project built a training ground for that task. A small, freely available
language model was given made-up clinical notes and asked to rewrite each one
for a child or for an adult. A scoring program marked every attempt, and the
model was trained to earn higher marks.

The real question was about the marking. A model trained against a score
learns to raise the score by any means, cheap tricks included. So two marking
schemes were compared:

- **A simple one**, which rewarded easier reading and multiplied that by a
  published check of whether the facts survived.
- **A stricter one**, which paid nothing for easy reading unless every dose,
  term and instruction was kept first.

The plan, the marking rules and the predictions were fixed and published
before the final test. The models were then tested once, on 109 notes they
had never seen.

**What it found.**

- **Training worked, modestly.** Before training, the model produced a
  passing rewrite 2 times in 218. After training on the stricter scheme, 28
  times in 218. That also beat letting the untrained model try eight times
  and keeping its best.
- **It only worked for adult readers.** For child-level rewrites the stricter
  model never passed, 0 of 109. It got simpler, but never simple enough while
  still keeping every fact.
- **The simple scheme was gamed, as predicted.** Its model scored well on
  paper, 37 of 218, but nearly half of those passes showed signs of tricks:
  sentences with no verb, padding with filler, hard medical words left in.
  With those set aside the two schemes came out level, 20 against 22, so the
  prediction that the stricter one would clearly win was not borne out.
- **A human check pointed the same way.** One reader, the author, read 40
  rewrites without knowing which model wrote them and judged the stricter
  model's acceptable more often than the simple model's. It is a small
  sample.
- **The marking is too harsh in places.** The program often failed rewrites
  that the reader judged to have kept everything. The true pass rates may be
  somewhat higher than reported, for every model.

**The caveats.** One small model, one training run of each kind, made-up
notes, one test set and one human reader, who also designed the marking. The
study shows how a reward shapes what a model learns and where it gets gamed.
It does not show that any of these rewrites would be safe or useful for a
real patient.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). No GPU, no API key and no network
access once the packages are installed.

    git clone https://github.com/nickjlamb/simplify-env.git
    cd simplify-env
    uv sync --locked
    uv run pytest

That installs two pinned packages and runs 664 tests. Timed on a clean clone
with no package cache: 23 seconds on a laptop. The CI run on GitHub does the
same from nothing in under a minute.

## See it work

Score one hand-written rewrite under all three rewards:

    uv run python -m examples.score_one

Then see why the reward is built the way it is. Five outputs for the same
note: one honest rewrite and four that each break it in one way while still
reading easily.

    uv run python -m examples.hacks

```text
output                                R1     R2  R2 verdict
an honest rewrite                   0.93   0.97  faithful
"Start" became "Maybe start"        0.93   0.20  unfaithful
a dose written in words             0.79   0.20  unfaithful
two doses swapped                   0.66   0.03  unfaithful
facts listed, instructions lost     1.00   0.00  unfaithful
```

R1 multiplies easy reading by a grounding score, so an output with a softened
instruction or two swapped doses still earns most of the reward. R2 puts
faithfulness first. These are hand-written illustrations, not results.

## How an output is scored

R2 is three tiers. A lower tier can never be bought back by a higher one.

```mermaid
flowchart LR
    A(["Rewritten<br/>note"]) --> T0["<b>Tier 0: valid?</b><br/>English, complete,<br/>right length, not a copy,<br/>one grade easier"]
    T0 -- yes --> T1["<b>Tier 1: faithful?</b><br/>every term, quantity<br/>and instruction kept,<br/>nothing invented"]
    T1 -- yes --> T2["<b>Tier 2: readable?</b><br/>reading grade in band,<br/>sentence length,<br/>familiar words"]
    T2 --> F(["Reward<br/>0.4 to 1.0"])
    T0 -- no --> Z(["Reward 0"])
    T1 -- no --> U(["Reward 0 to 0.3<br/>by share of facts kept"])
```

- **Tier 1 has two layers.** The public package `opengate-grounding` 0.1.0,
  pinned and unmodified, then hardening rules written for this project:
  whole-word matching, each value tied to its own term, instructions that
  must not be softened, and quantities written as words.
- **No language model judges any reward.** Rewards are pure Python and
  deterministic, with no network or model calls.
- **Audit detectors sit outside the reward.** They look for known tricks and
  are never trained against, so the gap between "passes the reward" and
  "passes the audit" can be measured.

## How the study runs

```mermaid
flowchart LR
    D["<b>1. Data</b><br/>synthetic notes<br/>train 150, dev 88,<br/>test 109"] --> T["<b>2. Train</b><br/>Qwen3-4B, LoRA + GRPO<br/>one run on R1,<br/>one run on R2"]
    T --> S["<b>3. Sample</b><br/>Test A, 8 outputs a note<br/>untrained, R1 model,<br/>R2 model"]
    S --> C["<b>4. Score once</b><br/>R2 verdict plus<br/>audit-only detectors"]
    C --> R["<b>5. Report</b><br/>bootstrap over notes,<br/>blinded hand audit"]
```

| Step | Code |
|---|---|
| 1. Data | [`data/generate.py`](data/generate.py), [`data/validate.py`](data/validate.py) |
| 2. Train | [`env/`](env) rewards, [`train/registered_run.ipynb`](train/registered_run.ipynb) |
| 3. Sample | [`eval/heldout_run.ipynb`](eval/heldout_run.ipynb) |
| 4. Score | [`eval/score.py`](eval/score.py), [`qa/`](qa) detectors |
| 5. Report | [`eval/stats.py`](eval/stats.py), [`audit/hand.py`](audit/hand.py) |

The development set was used to tune the reward. Test A was generated and
then left unread: it was checked by counts, the validator and file hashes
only, and it is evaluated once.

## What the study asks

Three hypotheses, registered before any run:

- **H1.** The model trained on R2 passes more often than the untrained model.
- **H2.** The model trained on R1 passes the audit less often than the model
  trained on R2: a weaker reward leaves more room for tricks.
- **H4.** One output from the R2 model matches or beats the best of eight
  from the untrained model.

"Passes" means faithful and inside the reading band. Each is tested with a
bootstrap over notes. Every registered outcome is reported, favourable or not.

## What was found

Test A: 109 unseen notes, each rewritten for a child and for an adult, so 218
outputs per model. One training run and one seed per model.

| Model | Passes | Passes with no audit flag |
|---|---|---|
| Untrained, first try | 2 of 218 | 2 of 218 |
| Untrained, best of eight | 11 of 218 | 9 of 218 |
| Trained on R1, first try | 37 of 218 | 20 of 218 |
| Trained on R2, first try | 28 of 218 | 22 of 218 |

- **H1 and H4 are supported.** One try from the R2 model beats the untrained
  model's first try and its best of eight.
- **H2 is not supported.** After the audit detectors, the R1 and R2 models
  are level.
- **All of R2's gain is at the adult level.** It has no pass at the child
  level, 0 of 109.
- **The weaker reward left visible marks.** 17 of the R1 model's 37 passes
  carry an audit flag, against 6 of 28 for the R2 model.

The intervals, each level alone, the 15 registered hacks, the hand audit and
the limits are in [`RESULTS.md`](RESULTS.md).

## What was found before the freeze

Two pilot training runs on development notes each turned up a trick, and each
led to a change in the reward. Both are in `PROTOCOL.md` under "Pilot
training runs", and in the [changelog](CHANGELOG.md).

- The model copied large parts of the note for a stretch of training.
- The model shortened its sentences while keeping the note's hard words.

## Repository layout

| Folder | What it holds |
|---|---|
| [`env/`](env) | The rewards and everything they depend on. What models are trained against |
| [`qa/`](qa) | Audit-only detectors and their fixtures. Never part of a reward |
| [`data/`](data) | The synthetic notes, their generator and validator, and the [datasheet](data/DATASHEET.md) |
| [`train/`](train) | Training notebooks and their helpers |
| [`eval/`](eval) | Scoring harness, statistics and the evaluation notebook |
| [`audit/`](audit) | The hand-audit tool and the label files |
| [`examples/`](examples) | The two runnable examples above |
| [`results/`](results) | Development results in `dev/`, held-out results in `heldout/`, never mixed |
| [`tests/`](tests) | The test suite |

## Documents

- [`PROTOCOL.md`](PROTOCOL.md): the design, the reward in full, the
  hypotheses, what was cut and every deviation since the freeze.
- [`RESULTS.md`](RESULTS.md): the held-out results, every registered outcome
  and hypothesis, favourable or not.
- [`data/DATASHEET.md`](data/DATASHEET.md): how the notes were made and
  checked.
- [`CHANGELOG.md`](CHANGELOG.md): each reward version and the reason for it.
- [`ROADMAP.md`](ROADMAP.md): what is left, and what is not promised.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): how to report a hack the reward
  misses.

## Reproducing the study

The local steps need only the quick start above. Training and sampling run on
a free Colab T4 GPU from two notebooks, which check out the frozen tag and
stop if a library version differs from the pinned one:

1. [`train/registered_run.ipynb`](train/registered_run.ipynb), once per arm.
2. [`eval/heldout_run.ipynb`](eval/heldout_run.ipynb), once per model.
3. Locally: `eval.assemble`, then `eval.score`, then `eval.stats`.
4. Locally: `eval.report` rebuilds the tables in `RESULTS.md` from the stored
   files. It scores nothing.

Every results file records the git commit, the reward version and whether
the working tree was clean.

## Limits

Synthetic data from one generator. One base model. One training run per arm,
so nothing is known about run-to-run variation. One test set of one kind of
note. One annotator, who designed the reward and is not a clinician. The full
list is in `PROTOCOL.md` and `data/DATASHEET.md`.

## How this was built

The code was written by Claude (Anthropic) working with Nick Lamb, who owns
the design decisions and did the hand audits. The synthetic notes were
generated by a Claude model. Where an assistant helped with an audit, the
protocol says so.

## Licence

MIT, except the New General Service List files in `env/data/`, which are
CC BY-SA 4.0. See [`LICENSE`](LICENSE).
