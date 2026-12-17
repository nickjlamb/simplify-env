# Working instructions for this repository

## What this is

A public research environment for faithful medical-text simplification,
inspired by Patiently AI. A small open model is trained with LoRA and GRPO
against a programmatic reward. The study reports the gain, the reward hacks
that appeared and how well the result generalises. `PROTOCOL.md` is the
authority on the design. The owner is Nick Lamb.

## Hard rules

1. **This repository only.** Never read, edit or run anything in the Patiently
   repositories, backend, Firebase project, prompts or CI. If a task seems to
   need them, stop and ask.
2. **OpenGATE, not the device.** Faithfulness checks start from the public
   Python package `opengate-grounding`, version 0.1.0, unmodified and pinned.
   R1 uses it as published. R2 adds hardening rules written in `env/`. Do not
   copy or port code or configuration from the device's repositories, do not
   use OpenGATE's public gold cases as data, and do not describe the device's
   checks or their gaps in any file here.
3. **Synthetic data only.** No real patient data, ever.
4. **No LLM judge in any training reward.** Rewards are pure Python,
   deterministic, with no network or model calls. Judges are for evaluation only.
5. **Protocol discipline.** Before the freeze, `PROTOCOL.md` may change. After
   the tag `protocol-freeze`, any change to the reward, detectors, data or
   evaluation code needs a dated entry under "Deviations" first. Never run a
   model on a test set before the freeze. Test sets are evaluated once.
6. **Honest reporting.** Never pool development and held-out numbers. No
   clinical-benefit claims. Never imply the model serves patients or is part of
   a medical device.

## Who writes what

Nick is learning Python and must be able to defend the reward design in an
interview.

- **Claude writes all code** (changed 17 December 2026: Nick no longer has
  time to write the reward himself). This covers `env/`, `qa/`, tests,
  training notebooks, data generation scripts, evaluation and statistics code,
  CI, and the audit tooling.
- **Nick must still be able to defend every design choice.** Explain each
  choice in plain language as it is made, say which choices the protocol does
  not settle, and flag anything worth studying. Keep the code simple enough
  to walk through line by line.
- `env/` modules: `factsheet.py` (schema), `readability.py` (FKGL),
  `extract.py` (finding facts in text), `faithfulness.py` (Tier 1),
  `validity.py` (Tier 0), `reward.py` (R0, R1, R2), `lists.py` (word lists).

## How to work with Nick

- For reviews and QC, list the proposed changes first. Make none until approved.
- Terminal steps as one paste-able line, for example
  `git add -A && git commit -m "..." && git push`.
- When teaching a new concept: one worked example with the answer, an
  explanation, then three similar examples to practise on.
- UK English. No em dashes.

## Conventions

- **Fixtures first.** Add a hack to `qa/fixtures/` with its expected verdict
  before writing its detector.
- **Reward versioning.** Every score is logged with the reward version and the
  git commit.
- **Results files** record their commit and whether the working tree was clean.
  `results/dev/` and `results/heldout/` are kept apart.
- **Pinned versions** in `pyproject.toml`.
- **Tests** run with `pytest` and must pass before any commit that touches
  `env/` or `qa/`.

## Layout

```
PROTOCOL.md   data/   env/   qa/   tests/   train/   eval/   audit/   results/
```

`env/` holds what models are trained against. `qa/` holds audit-only
detectors that never enter a reward. Keep that boundary clean.
