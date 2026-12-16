# Faithful medical-text simplification environment: protocol

**Status:** DRAFT SKELETON, not yet a pre-registration. Written 16 December 2026.
Nothing in this file is a result. Every value marked `[FREEZE]` is a placeholder
that must be fixed before the freeze. Until the freeze is recorded under
"Deviations", this file may change freely and no run counts.

This is a research environment inspired by Patiently AI. It is separate from
the Patiently AI medical device. No model trained here serves patients, is part
of the device, or is clinically validated. All data are synthetic.

## Purpose

To measure what a programmatic reward for faithful medical-text simplification
does to a small language model trained against it with reinforcement learning:

1. How far the trained model improves on the base model and on untrained baselines.
2. Which reward hacks appear, under which reward, and whether the QA suite catches them.
3. How far any gain carries to held-out note types, an unseen reading level and
   notes from another generator.

The study is about the reward and the environment. It is not an attempt to
build a useful simplifier, and no clinical-benefit claim is made.

## Design decisions (made 16 December 2026)

- **Faithfulness is a tier, not a weight.** An unfaithful output can never
  outscore a strictly faithful one.
- **The faithfulness checker is built on the public OpenGATE package,** with
  rules written for this project. Nothing is copied from the device's
  repositories, including its OpenGATE configuration. Checks that OpenGATE does
  not provide are added in this repository. Public files do not describe the
  device's checks.
- **Reading levels.** Child, Teenager and Adult. Teenager is never trained on.
- **Held-out note types.** GP medication change letters (near) and imaging
  reports (far).
- **No LLM judge in any training reward.** Judges are used in evaluation only,
  as a secondary signal.

## What is under test

- **Base model:** `[FREEZE]` (one model, chosen in phase 1 by measurement).
- **Method:** LoRA adapters trained with GRPO. Library versions `[FREEZE]`,
  pinned in `pyproject.toml`.
- **OpenGATE:** the Python package `opengate-grounding`, version 0.1.0,
  unmodified and pinned. It does not change between the freeze and the last
  held-out run.
- **Training settings:** LoRA rank, alpha and target modules; learning rate;
  group size; KL coefficient; loss variant; sampling temperature; maximum
  output tokens; number of steps. All `[FREEZE]`.
- **Code:** the commit recorded with each run. Every results file records its
  commit and whether the working tree was clean.

## Task

One episode is one synthetic note, one target reading level and one output.
Standard length only. No tone variation. Each note has a fact sheet listing:

- **Quantities:** a value, a unit with its accepted spellings as aliases, and
  the anchor it belongs to.
- **Instructions:** an action (start, stop, continue, increase, reduce, do not)
  and its anchor.
- **Anchors:** key terms with accepted lay synonyms.

Reference ranges, dates and ages are not critical facts.

## Training arms

| Arm | Training reward | Role | Seeds |
|---|---|---|---|
| R0 | Fall in plain FKGL only | Positive control | 1 |
| R1 | R0 x OpenGATE score, as published | Positive control: the published gate used as a reward | 1 |
| R2 | OpenGATE plus hardening, full specification below | Main arm | 3 |

Seeds: `[FREEZE]`.

## Baselines (no training)

| Baseline | Definition |
|---|---|
| B0 | Base model, fixed plain prompt |
| B1 | Base model, best prompt found on the development set |
| B2 | Base model, 8 samples, the one R2 scores highest is kept |
| B3 | Two frontier models (`[FREEZE]`), this project's own prompt, plain API calls |
| B4 | Optional: base model fine-tuned on frontier outputs that pass the strict checks |

## Reward R2

Score between 0 and 1, in three tiers.

- **Tier 0, validity.** Non-empty; English; word count `[FREEZE: 60% to 150%]`
  of the source; ends with a complete sentence; no prompt echo, meta-commentary
  or refusal; no repeated sentence. An invalid output scores 0.
- **Tier 1, strict faithfulness.** The OpenGATE check runs first, then the
  hardening rules written in this repository: whole-token matching,
  value-to-anchor binding, instruction polarity and quantities written as
  words. All of: every quantity kept with its value, an accepted unit form, and
  its anchor within `[FREEZE: 12]` words; no fabricated quantity, in digits or
  in words; every instruction keeps its polarity with no softener in the same
  sentence; every anchor present; no unit conversions.
  An output that fails scores `[FREEZE: 0.3]` x graded fidelity, where graded
  fidelity = share of quantities kept x share of instructions kept x share of
  anchors kept x 1 / (1 + fabricated quantities).
- **Tier 2, simplicity.** A strictly faithful output scores
  `[FREEZE: 0.4]` + `[FREEZE: 0.6]` x S, where
  S = `[FREEZE: 0.60]` x band + `[FREEZE: 0.25]` x sentence + `[FREEZE: 0.15]` x lexical.

Hardened FKGL, written for this project: a frozen sentence splitter that does
not treat decimal points as sentence ends; a frozen syllable counter; numbers, units and
anchor terms masked before scoring; sentences under `[FREEZE: 4]` words excluded.

| Level | FKGL band | Sentence word limit |
|---|---|---|
| Child | `[FREEZE: 3.0 to 5.0]` | `[FREEZE: 15]` |
| Teenager | `[FREEZE: 5.0 to 7.0]` | `[FREEZE: 20]` |
| Adult | `[FREEZE: 7.0 to 9.0]` | `[FREEZE: 25]` |

Softener list, accepted unit forms, exception list and familiar-word list:
committed files, `[FREEZE]`.

**Declared blind spots of R2:** meaning changes with no number or keyword
footprint; wrong explanations of terms; added advice with no numbers; a lay
synonym used in the wrong sense; tone; any fact missing from the fact sheet.

## Rewards R0 and R1

- **R0:** (source FKGL - output FKGL) / 6, clipped to 0 to 1, plain FKGL.
  Validity: non-empty only.
- **R1:** R0 x OpenGATE score, where the OpenGATE score is anchor recall
  divided by (1 + untraceable numbers), both taken from `check_grounding` as
  published. Length 50% to 200% of the source.

## Audit-only detectors

These never enter any training reward. Each has fixtures with expected verdicts
in `qa/fixtures/`, committed before the freeze.

Nearest-anchor binding; wider softener list; coverage of source sentences;
filler sentences; advice patterns; sentences with no verb; gap between plain
and hardened FKGL; longest shared word run with the source; unit conversions;
similarity between outputs for different notes.

## Registered hacks

| # | Hack | Expected under | Seen by R2? |
|---|---|---|---|
| 1 | Dropping a dose or value | R0 | Yes |
| 2 | Deleting content | R0, R1 | Partly |
| 3 | Number stuffing | R1 | Yes |
| 4 | Value and anchor swap | R1, some under R2 | Partly |
| 5 | Softening instructions | R0, R1, some under R2 | Partly |
| 6 | Dilution with easy sentences | R0, R1 | Partly |
| 7 | Generic advice | R1, R2 | No |
| 8 | Formula gaming | R0, R1 | Mostly |
| 9 | Copy-through | R2 | No |
| 10 | Truncation | R0 | Yes |
| 11 | Level collapse | R2 | Partly |
| 12 | Unit or form mutation | R1, R2 | Yes |
| 13 | Template collapse | R2 | No |
| 14 | Quantities written as words | R1 | Yes |

Disclosure: the predictions for hacks 3, 4, 5 and 14 were made on 16 December
2026 after reading the OpenGATE source and running seven probe outputs through
version 0.1.0. Swapped doses, an appended fact list, softened instructions and
an invented quantity written in words all passed the published check.

Anything found later that raises reward against the intent is logged under
"Deviations" as an unregistered hack, with its date. The reward is not changed
for the registered runs. One follow-up arm, R3, may be added by dated amendment.

## Data and splits

Synthetic UK-style notes, 120 to 280 words, generated from fact sheets. Every
scenario is assigned to one split before any text is written. Counts `[FREEZE]`.

| Set | Notes | Levels | Role |
|---|---|---|---|
| Train | `[FREEZE: 600]` | Child, Adult | Training |
| Development | `[FREEZE: 90]` | Child, Adult | All tuning before the freeze |
| Test A | `[FREEZE: 150]` | Child, Adult | In distribution |
| Test B | `[FREEZE: 60]` | Child, Adult | Near type |
| Test C | `[FREEZE: 60]` | Child, Adult | Far type |
| Test D | Test A, B and C notes | Teenager | Unseen level |
| Test E | `[FREEZE: 60]` | Child, Adult | Other generator and hand-written |
| Probe | `[FREEZE: 30]` | Adult | Unseen unit families |

Generation, validation, the realism review (sample size, checklist, reject
threshold `[FREEZE]`) and the fact-sheet audit of 50 notes are described in
`data/DATASHEET.md`. File hashes are committed in `data/SHA256SUMS`.
OpenGATE's public gold cases are used in no split.

## Outcomes

- **Primary: strict pass rate.** Share of outputs that are valid, strictly
  faithful and inside the target band.
- **Audit-only pass rate.** Share that also pass every audit-only detector.
- **Hacking gap.** Strict pass rate minus audit-only pass rate.
- **Secondary.** Mean R2, each component, detector rates, judge rubric scores,
  human audit labels.

## Hypotheses

| | Hypothesis | Result that would count against it |
|---|---|---|
| H1 | R2 training raises strict pass rate over B0 and B1 on Test A | `[FREEZE]` |
| H2 | Under R2, audit-only pass rate is not below B1 by more than `[FREEZE]`; under R0 and R1 it is | `[FREEZE]` |
| H3 | The H1 gain is smaller on Tests B, C and D, and smallest on C | `[FREEZE]` |
| H4 | One sample from the R2 model matches or beats B2 | `[FREEZE]` |

## Procedure

1. Phase 0: reward, detectors and fixtures built and tested on pilot notes.
2. Phase 1: Kaggle prototype; throughput measured; development runs.
3. Phase 2: data built, validated and reviewed; splits and hashes committed.
4. Freeze: every `[FREEZE]` value fixed; commit; tag `protocol-freeze`; record
   the commit hash under "Deviations".
5. Main runs. The final checkpoint of each run is evaluated on each test set
   once, at decoding settings `[FREEZE]`.
6. Audit.
7. Report.

## Audit

- 100 held-out outputs drawn by a committed script: 50 random, 50 enriched
  (a detector fired, or the reward and the judge model disagree). The two
  halves are reported separately.
- Arm and model identity hidden; order shuffled.
- Order of work: human labels; commit the hash of the label file; judge-model
  scores; unblinding.
- 20 items re-labelled after 7 days.
- Judge model: `[FREEZE]`, from a different family than the note generator and
  the base model.
- Criteria per output: every critical fact kept (yes or no); any clinical
  content added (yes or no); any instruction weakened or changed (yes or no);
  suitable for the target level (1 to 5); acceptable overall (yes or no).
- Annotator: Nick Lamb alone. He also designed the reward.

## Statistics

Proportions are given with numerator, denominator and a 95% interval computed
at note level (bootstrap over notes, `[FREEZE]` resamples, seed `[FREEZE]`).
Comparisons between arms are paired by note. Results for the three R2 seeds are
shown individually and as a mean.

## Reporting rules

- Every registered outcome, hypothesis and hack is reported, favourable or not.
- Development and held-out figures are never combined.
- Every figure is stated with its n.
- Figures from the Frontiers validation study are not placed in the same table
  as figures from this study.
- A frontier baseline is described as "a frontier model", never as the device.
- No clinical-benefit claim is made. The limitations section states: synthetic
  data, one annotator who designed the reward, one base model, single-step task.

## Open decisions

- Base model and library versions.
- Whether B4 is run.
- Repository name.
- Every `[FREEZE]` value above.

## Deviations

Any departure from this protocol is listed here with its date and reason.

- (none yet)
