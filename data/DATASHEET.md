# Datasheet

Status: **draft, written 17 December 2026.** Brought into line with the
protocol's scope reduction on 20 December 2026: three sets (Train,
Development, Test A) in place of eight. The development set has been
generated; Train and Test A have not. Everything marked `[FREEZE]` is a proposal to be fixed before the protocol
freeze. `PROTOCOL.md` is the authority; if the two disagree, the protocol wins.

## What the data are

Synthetic clinical notes written in UK style, each with a fact sheet, used to
train and evaluate a text-simplification model.

- **No real patient data.** No note is copied, paraphrased or adapted from a
  real record.
- **No identifiers, real or invented.** Notes carry no names, addresses, dates
  of birth, NHS numbers or hospital names. A patient is "the patient", "she"
  or "he". Invented names are left out so that no note can be mistaken for a
  real person's.
- **Nothing from OpenGATE's public gold cases,** and nothing from any medical
  device's repositories.
- The 12 hand-written notes in `data/pilot/` belong to no registered set.
  They were written before this datasheet and 10 of them break its rules:
  10 use the placeholder name "Example", 4 are below the minimum source
  difficulty and 4 mention a dose that is not on the fact sheet. They are
  kept as they are, as test material for the reward and detectors.

## Note types

| Type | Used in |
|---|---|
| Discharge summary | Train, Development, Test A |
| Clinic letter | Train, Development, Test A |
| Lab result letter | Train, Development, Test A |

Two further types, GP medication change letters and imaging reports, were
planned for held-out sets that the scope reduction dropped. `data/generate.py`
can still write them, but no set in the study uses them.

## How a note is made

1. **Scenario.** A short structured description: note type, condition,
   medicines, values and instructions. Scenarios are asked for by note type,
   30 at a time, and each request lists the scenarios already taken.
2. **Split.** Every scenario is assigned to one split before any note text is
   written. Two scenarios with the same condition and the same main medicine
   go to the same split `[FREEZE]`, so a test note is not a near copy of a
   training note.
3. **Fact sheet.** Written from the scenario, in the format defined in
   `env/factsheet.py`.
4. **Note.** Written by the generator model from the fact sheet and the
   scenario.
5. **Validation.** The note and its fact sheet go through the automatic
   validator below. A rejected note is regenerated up to `[FREEZE: 3]` times,
   then its scenario is dropped. The number rejected, and why, is reported.

**Counts.** Because scenarios and notes can be dropped, a run gives fewer
notes than it is asked for (88 of 90 for the development set). Train is
requested as 165 notes and the first 150 accepted, in order of note id, are
trained on. Test A is requested as 110 and every accepted note is used. A
split's file is written once and never topped up.

## What every note must satisfy

Checked by `data/validate.py`, which is pure Python. Run it on the pilot
notes with `uv run python -m data.validate`.

| Rule | Value | Why |
|---|---|---|
| Length | 120 to 280 words | Set in the protocol |
| Source difficulty | hardened FKGL from `[FREEZE: 11.0]` to `[FREEZE: 16.0]` | See below |
| Anchors | `[FREEZE: 3 to 6]` | Pilot range was 3 to 5; raised on 18 December 2026 to make room for the main diagnosis and every medicine |
| Quantities | `[FREEZE: 1 to 3]` | Pilot range |
| Instructions | `[FREEZE: 0 to 3]` | Pilot range |
| Every anchor, quantity and instruction on the sheet is found in the note | all | A fact the note does not state cannot be kept |
| The note passes Tier 1 of R2 against its own text | strict | Otherwise a perfect copy of the facts could still fail |
| The note is valid under Tier 0, apart from length | all | No fragments, refusals or repeats in the source |
| Values | digits, one number and one unit each | The fact sheet cannot express ranges or bare counts |
| No number and unit pair in the note beyond the fact sheet, apart from lengths of time ("review in 6 weeks") | none | A stray dose would be an unlisted critical fact |
| No identifiers | none found by pattern | See "What the data are" |
| Not a near copy of another note | shared three-word runs under `[FREEZE: 0.5]` | Avoids duplicates across splits |

**Source difficulty.** The first pilot notes averaged a hardened FKGL of 5.8.
None was above the adult band, so returning the note unchanged outscored every
real simplification. They were rewritten to 9.4 to 15.2 (mean 12.3).

The minimum is 11.0 (chosen 17 December 2026). The band part of the score
falls to zero at grade 11.0 for every level (since 19 December 2026; before
that only the adult slope reached as far as 11.0). A note at 11.0 or above
that is handed back unchanged gets no band credit at any level. Since reward
0.8.0-draft (19 December 2026) a copied note is also invalid and scores 0;
before that it could reach 0.64, and at 9.0 it would have kept two thirds of
its adult band credit and reached 0.88. The minimum is tied to that ceiling in the
reward: if one changes, the other changes with it. A test checks that the
ceiling is never above the minimum.

The maximum is 16.0 (added 17 December 2026). The first trial batch of 20
generated notes had a hardened FKGL of 17.2 to 25.4 (mean 20.8), far above
the hand-written pilot notes (9.4 to 15.2). A note that hard makes almost any
rewrite look like a large improvement, so the limit keeps generated notes in
the range of the pilot.

**Planned instructions.** Each note is planned with one instruction it must
contain, and the six actions take turns, so that "increase" and "reduce" are
as common as "start". In the first trial batch, with no plan, 15 of 33
instructions were "start" and 1 each were "increase" and "reduce". An
instruction must be something the patient is told to do about a medicine or
a behaviour; a referral or an arranged test is not one.

**Anchor terms and synonyms (changed 18 December 2026, prompt
0.3.0-draft).** An anchor term is the shortest wording in the note that still
names the thing ("potassium", not "serum potassium"), and every anchor that
is not a medicine name carries 2 to 4 plain-English synonyms. A qualifying
word is kept only where dropping it would name a different thing or result
("adjusted calcium"). A quantity is attached to the thing it measures. The
reason: in a development check of 16 baseline outputs that the faithfulness
check had failed, 13 were judged faithful by hand, and most had kept the fact
in plain words that the fact sheet did not list ("ECG" for "12-lead ECG", "a
lump" for "thyroid nodule"). The cost: a shorter anchor is easier to satisfy,
so "sodium" is also found in a sentence about urine sodium.

**What must be an anchor (changed 18 December 2026, prompt 0.4.0-draft).**
The main diagnosis or main abnormal finding, and every medicine the patient
is told to take, stop or change. A finding the note says is absent is not an
anchor, because the check looks only for the words and would accept "you had
a bleed" for "no bleed". "Do not" is used only for a complete ban, not for a
limit. Synonyms must not be broader or vaguer than the term. The reason: a
development check of 10 fact sheets from prompt 0.3.0-draft, read by Nick
Lamb and separately by the assistant that writes this code (a Claude model,
the same family as the generator). What the sheets listed was nearly all
right: 15 of 15 quantities and 11 of 12 instructions; the wrong one turned
"avoid on more than a few days a month" into "do not". Nick Lamb passed all
39 anchors; the assistant questioned five synonyms as too broad or vague.
What the sheets left out was the problem: 37 facts by Nick Lamb's count, of
which 13 were follow-up or arranged tests (left out on purpose), 10 were
advice the six actions cannot express, 9 were a diagnosis, main finding or
medicine, and 5 were dose frequency or duration. Labels:
`audit/labels/factsheets-dev-trial-4-seed0.jsonl`.

The same check was repeated on 10 fact sheets of the development set made
with prompt 0.4.0-draft, again read by Nick Lamb and separately by the
assistant. Nick Lamb judged all 72 listed facts right (42 anchors, 18
quantities, 12 instructions); the assistant questioned one synonym ("digoxin
overdose" for digoxin toxicity). He counted 32 facts left out: 15 follow-up
or arranged tests, 6 dose frequency or duration, 5 advice the six actions
cannot express, and 6 a diagnosis, main finding or medicine. Of those 6,
three are gaps (a hip fracture and constipation in one note, type 1 diabetes
in another), two are reassuring outcomes that the rules keep off the sheet,
and one is a qualifier dropped on purpose. The prompt was not changed again.
This is a development check on 10 notes by a non-clinician, not the
registered fact-sheet audit described under "Review by a person". Labels:
`audit/labels/factsheets-dev-seed0.jsonl`.

A lay synonym must mean exactly the same as its term. The
reward accepts any listed synonym as keeping the fact, so a loose one (a
broader group, one member of a group, a brand name) would let a wrong output
pass. The first trial batch had several, such as "ibuprofen" for
non-steroidal anti-inflammatory drugs. This is asked of the generator and
checked by hand in the fact-sheet audit; the validator cannot check it.

**Instruction-free notes.** Some lab letters carry no instructions. On such notes a generic text with the facts listed at the end is
strictly faithful (hack 3, "Partly" in the protocol). The share of notes with
no instructions is capped at `[FREEZE: 25%]` in Train and reported per set.

## Units

Unit families used in Train, Development and Test A `[FREEZE]`:

- mass: mg, g, micrograms
- time: days, weeks
- counts with a unit word: puffs, tablets
- length: mm, cm
- laboratory: mmol/L, g/L, mU/L

Unit families used in no set. They were held back for a probe set that the
scope reduction dropped, and the generator is still told not to use them:

- volume: ml
- dose units: units (as for insulin)
- rate: ml/hour
- proportion: %

Every unit in a fact sheet lists its accepted spellings as aliases.

## The generator

- **Model:** `[FREEZE: claude-opus-5-5]`, from Anthropic. A different model
  family from the base model that is trained (Qwen).
- **Script:** `data/generate.py`. The prompt text, its version, the effort
  setting and the seed are committed with it. Each run writes
  `generation.json` with the model that answered, the number of calls and
  tokens, and how many notes were rejected under each rule.
- **No sampling temperature is set.** The model does not accept one, so two
  runs with the same seed give different notes. The seed fixes only the plan:
  which note types are made and which notes carry no instructions. The data
  files, once written and hashed, are the record.
- **No fallback model.** If the generator declines a request, the scenario
  is dropped and logged. No other model is substituted.
- The generator is used to build data only. It is never called by a reward.

## Review by a person

- **Fact-sheet audit.** `[FREEZE: 20]` accepted training notes, drawn by a
  seeded shuffle, are checked by hand with `audit/hand.py`: every critical
  fact in the note is on the sheet, and nothing on the sheet is wrong. The
  error rate is reported. It was 50 notes before the scope reduction.
- **Realism, one question.** For each of the same 20 notes: does it read like
  a real UK note of its type, with plausible doses and findings? Yes, no or
  unsure, with a note. The count of each answer is reported. This replaces a
  separate realism review of 50 notes with a checklist and a threshold for
  regenerating the batch; there is now no such threshold, so a poor result is
  reported and not acted on.
- **Test A is not read.** No note of Test A is read by Nick Lamb, or by the
  assistant that writes this code, before the freeze. It is checked only by
  the validator and by its counts and hashes. The audit of training notes
  stands in for it, on the assumption that one generator and one prompt give
  both sets the same error rate.
- Both are done by Nick Lamb alone, who is not a clinician. This is a stated
  limit.

**Result of the fact-sheet audit (20 December 2026).** 20 accepted training
notes, drawn with seed 0, labelled by Nick Lamb alone with no assistant.

- **Facts listed.** All 143 were judged right: 80 anchors, 33 quantities and
  30 instructions.
- **Facts left out.** 41, at least one in every note. 22 are follow-up,
  arranged tests or referrals, which are left out on purpose. 11 are symptoms
  to report or act on and 4 are other advice (home monitoring, staying off
  school), which the six actions cannot express. 4 are a diagnosis, finding
  or medicine that should be on the sheet: anaphylaxis (`train-0142`, where
  only the peanut allergy is an anchor), non-specific abdominal pain
  (`train-0121`, where the presenting pain is the anchor), a ban on oxidant
  medicines (`train-0030`) and mildly impaired renal function
  (`train-0154`). So 4 of 20 notes have a gap of the kind that matters. An
  output can leave that fact out and still be strictly faithful.
- **Realism.** 19 yes, 1 no: `train-0148` is labelled a discharge summary
  and reads like a clinic letter.
- **Not comparable on one point.** In the development check of 10 notes,
  dose frequency ("once daily") was counted as left out, 6 times. Here it
  was not counted, although most notes state one. The 41 therefore
  understates what is left out by the earlier standard. The labels were not
  redone.
- **Cross-check.** The assistant that writes this code (a Claude model, the
  same family as the generator, so not independent) read the same 20 notes
  afterwards. It agreed with the four gaps and the one realism answer and
  found no further gap of that kind. It questioned three synonyms that Nick
  Lamb passed: "salt level in the blood" for sodium (`train-0122`), "weak
  bones" for osteoporosis (`train-0089`) and "GAS" for group A streptococcus
  (`train-0048`). It also noted that three of the 20 notes give potassium as
  exactly 4.6 mmol/L.
- **Nothing was changed.** Data files are written once and the prompt stays
  at 0.4.0-draft. Test A was not read; that it has the same error rate is
  assumed.

Labels: `audit/labels/factsheets-train-seed0.jsonl`, SHA-256
`c254f3ea4ad82b9bac307c090e7d2902e62d7f5fb90ca30a6e3565e6cad79833`.

## Files

```
data/scenarios.jsonl            every scenario with the split it was given
data/<split>/notes.jsonl        one note and its fact sheet per line
data/<split>/rejected.jsonl     rejected notes with the rules that failed
data/<split>/generation.json    summary of the run that built the split
data/SHA256SUMS                 one hash per data file, committed
```

Held-out sets are written once and not read by any model before the freeze.

## Trial batches

`data/trials/` holds generated batches that were made while tuning the
generator. They belong to no registered set and are kept only as a record.

| Batch | Prompt | Accepted | Why it was set aside |
|---|---|---|---|
| `dev-trial-1` | 0.1.0-draft | 20 of 20 | Too hard (mean FKGL 20.8), loose synonyms, 15 of 33 instructions were "start" |
| `dev-trial-2` | 0.2.0-draft | 19 of 20 | Nothing wrong found (FKGL 12.1 to 15.1, balanced instructions); set aside because a split is written in one run and the development set needs 90 notes |
| `dev-trial-4` | 0.3.0-draft | 87 of 90 | Was the development set for part of 18 December 2026. Numbers correctly tied and far more synonyms, but the main diagnosis or a medicine was missing from the sheet in several notes and some synonyms were too broad. The labels in `audit/labels/factsheets-dev-trial-4-seed0.jsonl` were made on this batch. No model was run on it |
| `dev-trial-3` | 0.2.0-draft | 88 of 90 | Was the development set until 18 December 2026. Anchor terms too specific and too few synonyms, so faithful outputs failed the check. The baseline run in `results/dev/baseline-qwen3-4b/`, its results file and the labels in `audit/labels/` were made on this batch |

## Limits

- Synthetic notes are cleaner and more uniform than real ones. Results say
  nothing about performance on real clinical text.
- One generator wrote every note, so a model may learn that generator's
  habits, and a gain on Test A may not carry to notes from another source.
  Nothing checks this since the scope reduction dropped Test E.
- Every note is one of three types. Nothing is known about other note types.
- The fact sheet is the definition of a critical fact. A fact missing from
  the sheet is invisible to the reward.
- How often a medicine is taken ("three times daily") is in most notes and
  on no fact sheet, because a quantity needs a number and a unit.
- Advice that is not start, stop, continue, increase, reduce or a complete
  ban is on no fact sheet: diet and lifestyle advice, which symptoms to
  report, a limit such as "on no more than two days a week". In the
  development check of 10 notes there were 10 such items. An output can drop
  or change this advice and still be strictly faithful.
- A finding the note says is absent is on no fact sheet, so an output that
  states the opposite is not caught by the reward.
- One development note, `dev-0080`, fails today's validator. Since reward
  0.6.0-draft its "a single drop" is read as 1 drop, and that dose is not on
  its fact sheet. The note was accepted before that rule existed and has not
  been changed. An output that says "two drops" is caught as a made-up
  number; an output that leaves the dose out is still strictly faithful.
- Doses and results are plausible, not clinically verified.

## Open decisions

- Scenario grouping is by exact condition and main medicine. Two scenarios
  that differ only in wording ("chest infection" and "pneumonia") count as
  different, so near-duplicates across splits are possible.
- Whether a stray length of time should be allowed. It is now, because
  follow-up times are in most letters; a stray length of treatment ("for 2
  days") passes with them.
- Whether the pilot notes should be rewritten to meet this datasheet.
- Whether to cap instruction-free notes, and at what share.
- How scenarios are grouped when assigning splits.
- Whether a clinician can be found to answer the realism question.
