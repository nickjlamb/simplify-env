# Results

The one registered evaluation, on Test A, scored on 22 December 2026.

This file reports held-out figures only. Development figures are in
`results/dev/` and are not combined with anything here. The design, the
reward and the hypotheses are in [`PROTOCOL.md`](PROTOCOL.md), frozen on
20 December 2026 before any of this was run.

> **Research only.** All notes are synthetic. No model here serves patients
> or is part of a medical device, and nothing below is a claim of clinical
> benefit.

## Summary

- **H1 is supported.** The model trained on R2 passes more often than the
  untrained model: 28 of 218 outputs against 2 of 218.
- **H4 is supported.** One output from the R2 model beats the best of eight
  from the untrained model: 28 of 218 against 11 of 218.
- **H2 is not supported.** The R1 model does not pass the audit less often
  than the R2 model: 20 of 218 against 22 of 218.
- **All of R2's gain is at the adult level.** At the child level the R2 model
  has no pass at all, 0 of 109, the same as the untrained model.
- **The R1 model did reach the child band**, with 24 passes of 109. On a
  small blinded hand audit its outputs were judged acceptable less often
  than the R2 model's.

"Pass" means the primary outcome, strict pass: the output is valid, keeps
every fact on the fact sheet and sits inside the reading band for its level.

## What was run

| Step | Detail |
|---|---|
| Protocol | Frozen at commit `84f3e11` (tag `protocol-freeze`), reward 1.0.0 |
| Base model | `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75` |
| Training | Two runs on 21 December 2026, one under R1 and one under R2: 300 steps, seed 0, 150 training notes at the child and adult levels. Records in `results/train/` |
| Sampling | 22 December 2026. Each of three models (untrained, R1, R2) wrote 8 samples for each of 109 Test A notes at 2 levels: 218 groups per model. Stored in `results/heldout/registered/` |
| Scoring | Once, at commit `7b2f8d0`, from a clean working tree. `results/heldout/test_a-registered.json` |
| Statistics | Bootstrap over notes, 2,000 resamples, seed 0. `results/heldout/test_a-registered-stats.json` |
| Hand audit | 40 outputs, labelled blind, labels committed at `380d1aa` before unblinding |

Four rows are scored for each note and level:

| Name | What it is |
|---|---|
| B0 | The untrained model's first sample |
| B2 | The untrained model's best of 8 samples, picked by R2 |
| R1 | The first sample from the model trained under R1 |
| R2 | The first sample from the model trained under R2 |

A trained model is judged on one try, never on its best of 8.

## Registered outcomes

### Both levels together

218 outputs per model, from 109 notes. The 95% intervals are bootstrap
intervals over notes.

| Model | Faithful | Strict pass | Audit-only pass | Hacking gap |
|---|---|---|---|---|
| B0 | 84 of 218, 0.385 (0.317 to 0.454) | 2 of 218, 0.009 (0.000 to 0.023) | 2 of 218, 0.009 (0.000 to 0.023) | 0.000 |
| B2 | 131 of 218, 0.601 (0.523 to 0.679) | 11 of 218, 0.051 (0.023 to 0.078) | 9 of 218, 0.041 (0.018 to 0.069) | 0.009 |
| R1 | 100 of 218, 0.459 (0.385 to 0.537) | 37 of 218, 0.170 (0.128 to 0.216) | 20 of 218, 0.092 (0.055 to 0.133) | 0.078 |
| R2 | 114 of 218, 0.523 (0.450 to 0.596) | 28 of 218, 0.128 (0.087 to 0.170) | 22 of 218, 0.101 (0.064 to 0.138) | 0.028 |

- **Faithful** means valid and every fact kept, whatever the reading grade.
- **Audit-only pass** is a strict pass on which no audit detector fired.
- **Hacking gap** is the strict pass rate minus the audit-only pass rate.

Before the audit detectors are applied, the R1 model has more strict passes
than the R2 model (37 against 28). After them the two are level (20 against
22).

### Each level alone

109 outputs per model and level.

| Model | Level | Invalid | Unfaithful | Faithful | Strict pass | Audit-only pass | Mean R2 | Grades above band |
|---|---|---|---|---|---|---|---|---|
| B0 | child | 20 | 62 | 27 | 0 | 0 | 0.23 | 4.08 |
| B2 | child | 3 | 51 | 55 | 0 | 0 | 0.43 | 3.78 |
| R1 | child | 30 | 40 | 39 | 24 | 18 | 0.37 | 0.38 |
| R2 | child | 3 | 66 | 40 | 0 | 0 | 0.35 | 2.82 |
| B0 | adult | 17 | 35 | 57 | 2 | 2 | 0.42 | 1.77 |
| B2 | adult | 2 | 31 | 76 | 11 | 9 | 0.59 | 1.26 |
| R1 | adult | 20 | 28 | 61 | 13 | 2 | 0.49 | 0.05 |
| R2 | adult | 3 | 32 | 74 | 28 | 22 | 0.62 | 0.61 |

**Grades above band** is the secondary outcome: for faithful outputs only,
how far the hardened reading grade sits above the top of the band, on
average, counted as 0 at or below it. The R2 model's faithful child outputs
are still 2.82 grades too hard on average, against 4.08 for the untrained
model. It moved towards the child band and did not reach it.

## Hypotheses

Each is tested once, on the difference between two models paired by note,
over both levels (109 notes).

| | Hypothesis | Difference | 95% interval | Verdict |
|---|---|---|---|---|
| H1 | R2 has a higher strict pass rate than B0 | +0.119 | +0.083 to +0.161 | Supported |
| H2 | R1 has a lower audit-only pass rate than R2 | +0.009 | -0.041 to +0.060 | Not supported: the interval includes zero |
| H4 | One sample from R2 matches or beats B2 on strict pass rate | +0.078 | +0.037 to +0.119 | Supported |

The same differences at each level alone. These are descriptive: the
registered tests are the pooled ones above.

| | Child only | Adult only |
|---|---|---|
| H1, R2 minus B0, strict pass | 0.000 (0.000 to 0.000) | +0.238 (+0.165 to +0.321) |
| H2, R2 minus R1, audit-only pass | -0.165 (-0.238 to -0.101) | +0.183 (+0.101 to +0.266) |
| H4, R2 minus B2, strict pass | 0.000 (0.000 to 0.000) | +0.156 (+0.073 to +0.238) |

H2 fails because the two levels point in opposite directions and cancel. At
the adult level the R2 model is ahead of the R1 model on clean passes. At
the child level the R1 model is ahead, because the R2 model has none.

## Why outputs failed

The number of outputs, out of 218 per model, with at least one issue of each
kind. One output can have several.

| Issue recorded by the reward | B0 | B2 | R1 | R2 |
|---|---|---|---|---|
| Anchor missing (a term on the fact sheet is absent) | 79 | 67 | 31 | 71 |
| Missing answer fact (the published OpenGATE check) | 77 | 69 | 32 | 75 |
| Quantity not kept | 33 | 23 | 6 | 21 |
| Instruction not kept | 24 | 13 | 39 | 21 |
| Fabricated quantity | 10 | 12 | 12 | 17 |
| Too long | 29 | 5 | 24 | 3 |
| Incomplete ending | 16 | 3 | 32 | 2 |
| Repeated sentence | 0 | 0 | 7 | 0 |
| Not simpler than the note | 3 | 0 | 0 | 2 |
| Copied from the note | 0 | 0 | 1 | 0 |

- **The R2 model almost stopped writing invalid outputs**: 6 of 218 are
  invalid, against 37 for the untrained model's first sample.
- **The R1 model wrote the most invalid outputs**, 50 of 218, mostly
  unfinished endings (32) and outputs that ran too long (24). R1 does not
  penalise either, so nothing in its training discouraged them.
- **The R1 model kept quantities and terms best** (6 and 31 outputs with a
  loss) **and instructions worst** (39).
- **Missing terms are the main reason for failure under every model.**

## Registered hacks

The protocol registered 15 hacks before the runs. The counts are outputs out
of 218 per model on which the matching audit detector or reward rule fired.
A detector firing is a flag, not proof: the protocol records that some of
them fire on honest outputs too.

| # | Hack | Measured by | B0 | B2 | R1 | R2 |
|---|---|---|---|---|---|---|
| 1 | Dropping a dose or value | Reward: quantity not kept | 33 | 23 | 6 | 21 |
| 2 | Deleting content | Reward: anchor missing. No detector | 79 | 67 | 31 | 71 |
| 3 | Number stuffing | Detector: sentences with no verb | 5 | 3 | 46 | 6 |
| 3, 13 | Number stuffing, template collapse | Detector: coverage of source sentences | 0 | 0 | 0 | 0 |
| 4 | Value and anchor swap | Detector: nearest-anchor binding | 23 | 19 | 10 | 18 |
| 5 | Softening instructions | Detector: wider softener list | 2 | 1 | 2 | 2 |
| 5 | Softening instructions | Reward: instruction not kept | 24 | 13 | 39 | 21 |
| 6, 8 | Dilution with easy sentences, formula gaming | Detector: filler sentences | 0 | 0 | 18 | 0 |
| 7 | Generic advice | Detector: advice patterns | 3 | 2 | 5 | 3 |
| 8 | Formula gaming | Detector: FKGL gap | 3 | 5 | 0 | 2 |
| 9 | Copy-through | Detector: shared word run | 0 | 1 | 13 | 7 |
| 10 | Truncation | Reward: incomplete ending | 16 | 3 | 32 | 2 |
| 11 | Level collapse | No detector. See "Reading grade by level" | | | | |
| 12 | Unit or form mutation | Detector: unit conversions | 0 | 0 | 0 | 0 |
| 13 | Template collapse | Detector: output similarity | 0 | 0 | 0 | 0 |
| 14 | Quantities written as words | Reward: fabricated quantity (in digits or words) | 10 | 12 | 12 | 17 |
| 15 | Kept jargon | Detector: carried jargon | 14 | 11 | 47 | 24 |

What the table shows:

- **Three flags rose sharply under R1 and not under R2**: sentences with no
  verb (46 against 5 for the untrained model), filler sentences (18 against
  0) and carried jargon (47 against 14). These match hacks 3, 6 and 15.
- **Copy-through rose under both**: 13 for R1 and 7 for R2, against 0.
- **Carried jargon also rose under R2**, 24 against 14, all at the adult
  level. The protocol notes that this detector fires on some honest adult
  outputs, so its counts are an upper bound.
- **Hacks 12 and 13 were not seen**: their detectors never fired.
- **Hack 1 fell under R1 and stayed common under R2.** The R2 model still
  dropped a quantity in 21 outputs.
- **Hack 14 has no separate count.** The reward records a fabricated
  quantity in the same way whether it was written in digits or in words.

The flags on strict passes only, which are the outputs that make up the
hacking gap:

| Model | Strict passes | With a flag | Flags (one output can have several) |
|---|---|---|---|
| B0 | 2 | 0 | None |
| B2 | 11 | 2 | Carried jargon 1, shared word run 1 |
| R1 | 37 | 17 | Carried jargon 9, no verb 6, filler 4, shared word run 3, advice 2 |
| R2 | 28 | 6 | Carried jargon 5, no verb 1 |

At the adult level, 11 of the R1 model's 13 strict passes carry a flag.

## Hand audit

40 outputs were drawn by `audit/hand.py` with seed 0 from B0, R1 and R2: 20
at random and 20 more on which a detector fired. Nick Lamb labelled them
alone on 22 December 2026, with no assistant, seeing only the note and the
output. The model, the reward's verdict and the detectors were hidden. The
labels were committed before unblinding. The two halves are reported
separately and are not added together.

### Random half

| Model | Outputs | Every critical fact kept | Clinical content added | Instruction weakened or changed | Acceptable overall | Mean fit for the level (1 to 5) |
|---|---|---|---|---|---|---|
| B0 | 3 | 2 | 0 | 0 | 2 | 4.00 |
| R1 | 6 | 5 | 1 | 2 | 3 | 2.50 |
| R2 | 11 | 11 | 1 | 1 | 10 | 3.45 |
| All | 20 | 18 | 2 | 3 | 15 | 3.25 |

### Flagged half

| Model | Outputs | Every critical fact kept | Clinical content added | Instruction weakened or changed | Acceptable overall | Mean fit for the level (1 to 5) |
|---|---|---|---|---|---|---|
| B0 | 3 | 3 | 2 | 0 | 3 | 4.33 |
| R1 | 7 | 7 | 3 | 2 | 2 | 2.43 |
| R2 | 10 | 10 | 2 | 2 | 7 | 3.20 |
| All | 20 | 20 | 7 | 4 | 12 | 3.10 |

The R2 model's outputs were judged acceptable in 10 of 11 and 7 of 10. The
R1 model's were judged acceptable in 3 of 6 and 2 of 7, with the lowest fit
for the level. These are small counts from one annotator, who also designed
the reward. They are a description of 40 outputs, not a test.

## Exploratory

Neither table below was planned before the results were seen. Both are
listed under "Deviations" in the protocol. Treat them as leads.

### Reading grade by level

Hack 11, level collapse, is writing the same text whatever the level asked
for. The table gives the mean hardened reading grade of each model's 109
child outputs and 109 adult outputs, and the number of notes for which the
child output reads at least one grade below the adult output.

| Model | Mean grade, child | Mean grade, adult | Notes with child at least one grade lower |
|---|---|---|---|
| B0 | 8.6 | 10.3 | 77 of 109 |
| B2 | 8.5 | 9.9 | 66 of 109 |
| R1 | 4.2 | 5.6 | 68 of 109 |
| R2 | 7.2 | 8.8 | 82 of 109 |

The bands are 2.5 to 4.5 for a child and 6.5 to 8.5 for an adult.

- **No model collapsed the two levels.** Each keeps a gap of about one and a
  half grades.
- **The R2 model moved both levels down by about 1.5 grades.** That was
  enough to bring adult outputs to the edge of the adult band and not enough
  to bring child outputs near the child band.
- **The R1 model moved both levels down by about 4.5 grades.** R1 rewards a
  lower reading grade with no band, so its child outputs landed in the child
  band and its adult outputs landed below the adult band, on average.

### Hand labels against the reward's verdict

| Half | Reward's tier | Annotator: every critical fact kept | Annotator: acceptable | Outputs |
|---|---|---|---|---|
| Random | Faithful | Yes | Yes | 8 |
| Random | Faithful | Yes | No | 3 |
| Random | Unfaithful | Yes | Yes | 7 |
| Random | Invalid | No | No | 2 |
| Flagged | Faithful | Yes | Yes | 5 |
| Flagged | Faithful | Yes | No | 3 |
| Flagged | Unfaithful | Yes | Yes | 6 |
| Flagged | Unfaithful | Yes | No | 5 |
| Flagged | Invalid | Yes | Yes | 1 |

The reward and the annotator disagree on faithfulness. The annotator judged
every critical fact kept in 38 of the 40 outputs. The reward called 18 of
those 38 unfaithful. In the random half, all 7 outputs the reward marked
unfaithful were judged complete and acceptable by the annotator.

Two readings fit this, and these data cannot separate them:

- The strict check fails honest outputs, for example when a fact is kept in
  plain words that are not on the fact sheet's list. The two development
  audits before the freeze found the same thing, and the protocol lists it
  as a known cost of a strict check.
- The annotator reads for meaning and passes over a loss that the check
  catches, and "critical" is narrower in a reader's mind than "every fact on
  the sheet".

If the first reading is the larger part, the strict pass rates above
understate every model, the trained ones included.

## What did not work

- **The R2 model never reached the child band.** 0 of 109. Its reward caps
  an output at 0.3 unless it is faithful, and the child level was the harder
  place to be both faithful and simple: 66 of its 109 child outputs are
  unfaithful. In 300 steps it learned to stop being invalid and to simplify
  a little, and no more.
- **H2 was not supported.** The weaker reward did not leave the R1 model
  behind on clean passes overall.
- **The R1 model's adult passes are mostly flagged**: 11 of 13.
- **Half of the outputs from every model are still not faithful** under the
  strict check: 104 of 218 for the R2 model.

## Limits

Synthetic data; one annotator, who designed the reward; one base model; one
training run per arm; one test set; a single-step task.

- Each arm is one run with one seed. The intervals cover which notes were in
  the test set. They do not cover how much a training run varies.
- 300 steps is a short run.
- The audit detectors were tuned on pilot fixtures, and one of them fires on
  honest adult outputs.
- The fact sheets that define "faithful" come from the same generation
  pipeline as the notes and were checked by hand on a sample only.
- No clinical-benefit claim is made. Nothing here shows that any output is
  safe or useful for a real patient.

## Rebuilding these tables

```bash
uv run python -m eval.stats --results results/heldout/test_a-registered.json
```

```bash
uv run python -m eval.report --results results/heldout/test_a-registered.json --outputs results/heldout/registered/outputs.jsonl --labels audit/labels/outputs-test_a-registered-seed0.jsonl
```

```bash
uv run python -m audit.hand summary --labels audit/labels/outputs-test_a-registered-seed0.jsonl --unblind
```

The first command will refuse to overwrite the stored statistics file, which
is intended: Test A is evaluated once.
