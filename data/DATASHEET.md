# Datasheet

Status: **draft, written 17 December 2026.** No notes have been generated.
Everything marked `[FREEZE]` is a proposal to be fixed before the protocol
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

## Note types

| Type | Used in |
|---|---|
| Discharge summary | Train, Development, Test A, Test E |
| Clinic letter | Train, Development, Test A, Test E |
| Lab result letter | Train, Development, Test A, Test E |
| GP medication change letter | Test B only (near type) |
| Imaging report | Test C only (far type) |

The Probe set uses the three training types with unit families that appear
in no other set (see "Units").

## How a note is made

1. **Scenario.** A short structured description: note type, condition,
   medicines, values and instructions. Scenarios are generated in one batch.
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

## What every note must satisfy

Checked by `data/validate.py` (not yet written). It is pure Python.

| Rule | Value | Why |
|---|---|---|
| Length | 120 to 280 words | Set in the protocol |
| Source difficulty | hardened FKGL of `[FREEZE: 9.0]` or more | See below |
| Anchors | `[FREEZE: 3 to 5]` | Pilot range |
| Quantities | `[FREEZE: 1 to 3]` | Pilot range |
| Instructions | `[FREEZE: 0 to 3]` | Pilot range |
| Every anchor, quantity and instruction on the sheet is found in the note | all | A fact the note does not state cannot be kept |
| The note passes Tier 1 of R2 against its own text | strict | Otherwise a perfect copy of the facts could still fail |
| The note is valid under Tier 0, apart from length | all | No fragments, refusals or repeats in the source |
| Values | digits, one number and one unit each | The fact sheet cannot express ranges or bare counts |
| No number and unit pair in the note beyond the fact sheet, unless the unit is not in the unit lexicon | none | A stray dose would be an unlisted critical fact |
| No identifiers | none found by pattern | See "What the data are" |
| Not a near copy of another note | shared three-word runs under `[FREEZE: 0.5]` | Avoids duplicates across splits |

**Source difficulty.** The first pilot notes averaged a hardened FKGL of 5.8.
None was above the adult band, so returning the note unchanged outscored every
real simplification. They were rewritten to 9.4 to 15.2 (mean 12.3). The
proposed minimum of 9.0 is one grade above the top of the adult band (8.0).
That margin is thin. For the adult level the band part of the score falls
to zero 3 grades above the band, at 11.0. A note at 9.0 handed back unchanged
keeps two thirds of its band score and can reach an R2 of 0.88. A note at
11.0 or above can reach 0.64 at most. The pilot copies averaged 0.63.

**Instruction-free notes.** Imaging reports and some lab letters carry no
instructions. On such notes a generic text with the facts listed at the end is
strictly faithful (hack 3, "Partly" in the protocol). The share of notes with
no instructions is capped at `[FREEZE: 25%]` in Train and reported per set.

## Units

Unit families used in Train, Development and Tests A to E `[FREEZE]`:

- mass: mg, g, micrograms
- time: days, weeks
- counts with a unit word: puffs, tablets
- length: mm, cm
- laboratory: mmol/L, g/L, mU/L

Unit families held back for the Probe set `[FREEZE]`:

- volume: ml
- dose units: units (as for insulin)
- rate: ml/hour
- proportion: %

Every unit in a fact sheet lists its accepted spellings as aliases.

## The generator

- **Model:** `[FREEZE]`. A different model family from the base model that is
  trained and from the evaluation judge.
- **Settings:** prompt text, temperature and seed are committed with the
  generation script. The script records the model version returned by the
  provider.
- **Test E:** half written by a second generator from another family
  `[FREEZE]`, half written by hand by Nick Lamb `[FREEZE]`.
- The generator is used to build data only. It is never called by a reward.

## Review by a person

- **Realism review.** A random sample of `[FREEZE: 50]` notes across sets is
  read against a checklist: plausible doses, plausible combination of
  findings, UK spelling and terms, reads like the stated note type. If more
  than `[FREEZE: 10%]` fail, the generator prompt is revised and the batch is
  regenerated.
- **Fact-sheet audit.** 50 notes are checked by hand: every critical fact in
  the note is on the sheet, and nothing on the sheet is wrong. The error rate
  is reported.
- Both are done by Nick Lamb, who is not a clinician. This is a stated limit.

## Files

```
data/<split>/notes.jsonl     one note and its fact sheet per line
data/<split>/rejected.jsonl  rejected notes with the rule that failed
data/SHA256SUMS              one hash per data file, committed
```

Held-out sets are written once and not read by any model before the freeze.

## Limits

- Synthetic notes are cleaner and more uniform than real ones. Results say
  nothing about performance on real clinical text.
- One generator wrote almost all notes, so a model may learn that
  generator's habits. Test E is the only check on this.
- The fact sheet is the definition of a critical fact. A fact missing from
  the sheet is invisible to the reward.
- Doses and results are plausible, not clinically verified.

## Open decisions

- The generator model, and the second generator for Test E.
- Whether the minimum source difficulty should be 9.0 or 11.0. At 11.0 an
  unchanged note gets no band credit at any level, but 4 of the 12 pilot
  notes would be rejected.
- Whether to cap instruction-free notes, and at what share.
- Which unit families are held back for the Probe set.
- How scenarios are grouped when assigning splits.
- Whether a clinician can be found for the realism review.
