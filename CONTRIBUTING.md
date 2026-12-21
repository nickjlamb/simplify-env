# Contributing

Thank you for looking. This is a one-person research study with a frozen
protocol, so it works a little differently from a software library.

## What is most useful

- **A hack the reward misses.** An output that scores well under R2 and is
  plainly wrong or useless. This is the most valuable thing you can send.
- **A faithful output the reward fails.** The opposite mistake.
- **An error** in the protocol, the datasheet, the statistics or the code.
- **A question** about a design choice. If the answer is not in
  `PROTOCOL.md`, that is a gap worth fixing.

Open an issue for any of these. For a hack or a false failure, include the
note id, the reading level and the output text.

## What cannot change yet

The protocol was frozen at the tag `protocol-freeze`. Until the results are
reported, the reward, the detectors, the data and the evaluation code stay as
they are. A hack found now is logged under "Deviations" in `PROTOCOL.md` as an
unregistered hack, with its date. The reward is not changed to catch it. That
is the point of freezing.

Pull requests that touch `env/`, `qa/`, `data/`, `eval/` or `train/` will
therefore wait until after the write-up. Documentation fixes and new tests
are welcome at any time.

## Setting up

Needs [uv](https://docs.astral.sh/uv/).

    git clone https://github.com/nickjlamb/simplify-env.git
    cd simplify-env
    uv sync --locked
    uv run pytest

Every test should pass. Nothing needs a GPU, a network connection or an API
key.

## House rules

- **Fixtures first.** A new hack goes into `qa/fixtures/` with its expected
  verdict before any detector is written for it.
- **`env/` and `qa/` stay apart.** `env/` holds what models are trained
  against. `qa/` holds audit-only detectors, which never enter a reward.
- **Rewards are pure Python.** Deterministic, with no network and no model
  calls. No language model judges a training reward.
- **Synthetic data only.** Never add real patient data, in any form.
- **No clinical claims.** Nothing here may suggest that a model serves
  patients or is part of a medical device.
- **Tests pass before a commit** that touches `env/` or `qa/`.
- **Pinned versions** in `pyproject.toml` and `uv.lock`.
- **UK English.**

## Reporting something sensitive

If you find real personal data anywhere in this repository, please do not
quote it in a public issue. Open an issue that says only that you have found
some, and where.
