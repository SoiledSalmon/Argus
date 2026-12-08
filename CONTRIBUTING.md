# Contributing

Thanks for working on Argus. Start with [docs/HANDOVER.md](docs/HANDOVER.md), which covers status and next steps, and [docs/architecture.md](docs/architecture.md), which explains how the code fits together. This page is about *how* to make changes.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

- You need Python 3.12+.
- On Windows, set `PYTHONUTF8=1`.
- For a GPU, see the README.
- **New dependencies:** add them to `requirements.txt` with an exact version pin, and say why in the PR. Everything must still install and run on a CPU-only laptop (CLAUDE.md rule 7).

## The rules that keep results trustworthy

These come from [CLAUDE.md](CLAUDE.md) and [docs/decisions.md](docs/decisions.md). A PR that breaks one needs a new decision first.

1. **Reproducible:**
   - every source of randomness is seeded
   - every reported number comes from `python -m radar.core.run`, never from a notebook
2. **The app never trains.** It only loads saved models and results.
3. **Real data enters only as a new `source`** through a loader. The contract, `radar/core/` and `app/` don't change for a new dataset.
4. **Friend/Foe is a grouping we define.** Never present it as ground truth, in code, UI or writing.
5. **It must run on CPU,** and the synthetic runs take minutes.
6. **Never commit** `data/`, `models/` or `results/**/raw/`. They are gitignored; keep it that way.

## Branches and pull requests

- `main` is always runnable, with green tests and an app that starts.
- Work on a prefixed branch, then open a small PR into `main`:
  - `sar/…`, `signal/…`, `core/…` or `app/…` for code
  - `docs/…` for documentation
- Fill in the PR template. If the change moves any reported number, the PR must include:
  - the regenerated `results/` from `python -m radar.core.run --final`
  - a line in `docs/decisions.md`
- If several people work at once, agree on file ownership the way D2 did (split by data type) to avoid merge conflicts.

## Tests

- Run `pytest` before every PR. The whole suite takes about 8 minutes, because one session-scoped quick run of everything is shared by many tests.
- For quicker loops, run one file or test: `pytest tests/test_contract_sar.py -k sample`.
- **Fix a bug with a test first:**
  - write a test that fails because of the bug
  - fix the code
  - watch the test pass
  - Recent examples are `test_svm_calibration_is_not_inverted_on_class_ordered_grouped_labels` and `test_sample_skips_corrupt_file`.
- Loader tests use the fixture trees in `tests/fixtures_data.py`, never the real datasets, so CI and fresh clones need no downloads.
- Tests must never write to the repo's `results/`; they use a temporary `RADAR_ROOT`.
- App pages are tested with Streamlit's `AppTest`. Keep the widget keys `data`, `source_{data}` and `split_{data}_{source}`.

## Recording decisions

[docs/decisions.md](docs/decisions.md) is the project's memory. It records why things are the way they are:

- **A decision the team agrees on** (scope, data, protocol, contract): add `## D<n>. Title *(who, date)*` with **Decision**, **Why** and, if useful, **Rejected**. Don't edit an old decision. Supersede it with a new one and say so in both.
- **A judgement call while implementing** that the docs leave open: one line under *Implementer calls*, in the form `- YYYY-MM-DD: what you chose. Why.`
- **An environment or data-prep divergence** (a version, a download step, a preprocessing choice): record it in the README and in `decisions.md`.

## Commit messages

Use the conventional style already in the history: `type(scope): summary`, for example:
- `feat(sar): …`
- `fix(core): …`
- `docs: …`
- `results: …`

Say *why* in the body when it isn't obvious. Give numbers when results move (`svm .27 -> .72`).

## Code style

- Follow the surrounding code: small functions, type hints, one-line docstrings that say why, and decision numbers (Dn) in comments where a choice comes from a decision.
- No new abstraction without a second user.
- `core/` and `app/` touch data only through the contract (`radar/contracts.py`, `radar/registry.py`).

## Conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).
