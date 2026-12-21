# Roadmap

## Committed by the protocol

These steps are fixed by `PROTOCOL.md`. Their order cannot change, and each
is done once.

- [x] Synthetic data: training, development and test sets
- [x] Hand audit of 20 fact sheets
- [x] Protocol freeze (`protocol-freeze`, 20 December 2026)
- [x] Registered training run, arm R1 (300 steps)
- [ ] Registered training run, arm R2 (300 steps)
- [ ] Sampling on Test A: untrained model, R1 model, R2 model
- [ ] One scoring of Test A, with bootstrap intervals for H1, H2 and H4
- [ ] Blinded hand audit of 40 outputs
- [ ] Write-up: every registered outcome and hypothesis, favourable or not

## Possible follow-ups

Not promised. Each was cut from the original design to keep the study small,
and `PROTOCOL.md` records what is lost without it.

- More seeds per arm, to measure run-to-run variation.
- Longer runs (900 steps, against 300).
- Further test sets: other note types, the teenager reading level, notes
  from a second generator, and unseen unit families.
- More baselines: a tuned prompt and a frontier model.
- A second annotator for the hand audits, ideally a clinician, and an
  evaluation-only judge model.
- One follow-up arm, R3, which the protocol allows by dated amendment.

## Not planned

- Any use with real patients or real patient data.
- Packaging the trained model for use outside this study.
