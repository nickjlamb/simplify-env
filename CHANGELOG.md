# Changelog

What changed, and why. Rebuilt from the git history. Dates are 2026.

The version numbers below are versions of the **reward** (`REWARD_VERSION` in
`env/reward.py`), which every logged score carries. Versions ending in
`-draft` were development versions; no registered run used them.

## After the freeze

Any change here is also listed, with its reason, under "Deviations" in
`PROTOCOL.md`.

- **22 December.** The scripts that wrote the three Colab notebooks added to
  `train/` and `eval/`, with a test that each rebuilds its notebook byte for
  byte. No notebook changed. Package version set to 1.0.0.
- **22 December.** The registered evaluation. Three models sampled on Test
  A, scored once under reward 1.0.0, and the statistics run. 40 outputs
  labelled blind and unblinded after the labels were committed.
  [`RESULTS.md`](RESULTS.md) added, with `eval/report.py`, a script that
  rebuilds its tables from the stored files and scores nothing.
- **21 December.** Both registered training runs (R1 and R2, 300 steps each)
  completed and their records stored in `results/train/`.
- **21 December.** README, licence, examples, roadmap, contributing guide and
  this changelog added. One sentence of the protocol reworded. No reward,
  detector, data or evaluation code changed.
- **20 December.** One test corrected: it had asserted that the repository
  was not frozen.

## 1.0.0, protocol freeze (20 December)

The reward the registered runs are trained and scored against. Identical in
behaviour to 0.11.0-draft. Tag: `protocol-freeze`.

- Study reduced to two arms (R1, R2), one seed each, one test set. The
  protocol lists everything that was cut and what is lost with each cut.
- Training set (163 notes, first 150 used) and Test A (109 notes) generated.
- A hand audit of 20 training fact sheets recorded.
- Library versions and the model revision pinned for the training notebooks.
- A test now holds a fingerprint of the frozen reward's scores.

## 0.11.0-draft (20 December)

- Reading bands moved up by half a grade for every level. The child band was
  below what faithful rewrites of these notes could reach.

## 0.10.0-draft (20 December)

- Word familiarity is now measured against the note itself, using a published
  word list (the New General Service List), not a fixed share of long words.
- **Why:** a 300-step pilot run learned to shorten its sentences while keeping
  the note's hard words. Recorded in the protocol as hack 15.

## 0.9.1-draft (19 December)

- Terms of equal length are masked in a fixed order, so the same output always
  gets the same score.

## 0.9.0-draft (19 December)

- The softener rule narrowed to the sentence that carries the instruction.
- Nine more wordings accepted for "go and get help".
- **Why:** a second hand audit found faithful outputs failing on these.

## 0.8.0-draft (19 December)

- An output that copies the note, or is not at least one grade easier to
  read, is invalid and scores 0.
- **Why:** copying was the cheapest way to keep every fact.

## 0.7.0-draft (19 December)

- Outside the reading band the score slopes down to 0 at grade 11 for every
  level, so a hard output always has a reason to get easier.

## 0.6.0-draft (18 December)

- Four compound number forms are read ("fortnightly" as 2 weeks,
  "two-monthly" as 2 months), and American spellings match British ones
  ("hemoglobin" for "haemoglobin").

## 0.5.0-draft (18 December)

- Small words are interchangeable inside a term ("blood in your urine").
- Two complaints of the published check are set aside in R2 when the
  project's own rules find the fact.
- **Why:** the first hand audit of outputs that had failed found most of a
  sample to be faithful.

## 0.4.0-draft (17 December)

- The window between a value and its term widened to 16 words.
- Outputs made of sentence fragments are invalid.

## 0.3.0-draft (17 December)

- An instruction needs an explicit cue word, and any softened instruction
  counts as lost.

## 0.2.0-draft (17 December)

- Reading bands moved down one grade after hand-written pilot notes showed
  the first bands were too high.
- Pilot notes and one hand-written fixture per predicted hack added.

## 0.1.0-draft (17 December)

- First version of R0, R1 and R2, with the fact-sheet schema, the plain and
  hardened reading-grade formulas, and the validity and faithfulness tiers.
