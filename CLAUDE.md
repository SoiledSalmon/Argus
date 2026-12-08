# CLAUDE.md

This repo is the **AIML Lab semester project "Target Classification from Radar Signal Data"** (RVCE), built by a team of three. The system classifies radar targets by **object type** and by **Friend/Foe** from two kinds of input:

- SAR image chips
- Raw radar waveforms

It compares classical ML (SVM, Random Forest, XGBoost on handcrafted features) with CNNs.

Before doing anything, read these:

- `docs/brief.md`: what we're building, why, what success looks like, scope, and the timeline.
- `docs/decisions.md`: every agreed decision and the reason behind it. Treat them as settled. Don't reopen them without asking.
- `docs/HANDOVER.md`: current status, known issues, next steps and gotchas.
- `docs/architecture.md`: how the code fits together and how to extend it.

## Current phase

**Complete for the final evaluation (2026-12-08); now in maintenance and extension.** Every brief goal is met. Real SAR data (Kaggle MSTAR, SAMPLE), 8 protocols, 3 seeds, the report and the polished demo are on `main`. Next steps are in `docs/HANDOVER.md`. Any change that moves a reported number must be followed by `python -m radar.core.run --final` and a committed `results/`.

## Rules that always apply

1. **Respect the current ownership agreement** (D17). D2's per-person paths applied up to the MVP. When several people work in parallel, they agree on ownership first; ask whose paths you are working in. With a single editor, the whole repo is open.
2. **The shared contract is frozen** (v2, D12). Changing it requires agreement from the whole team. Code in `core/` and `app/` may use a data type only through the contract.
3. **Everything is reproducible.** Every source of randomness is seeded, and every reported number comes from the run command, never from an ad-hoc notebook.
4. **The demo app never trains.** It only loads saved models and results.
5. **Synthetic first.** Adding real data later must only mean adding a new data source/loader. It must never change the contract, `core/` or `app/`.
6. **Friend/Foe is a documented grouping of object-type classes**, not independent ground truth. Never present it otherwise.
7. **It must run on CPU** (laptops / free Colab). Training on synthetic data should take minutes, not hours.
8. **Keep `main` runnable.** Work on prefixed branches (`sar/…`, `signal/…`, `core/…`, `app/…`, `docs/…`) and merge small PRs often (see `CONTRIBUTING.md`).
9. New dependencies are pinned in `requirements.txt` with a reason, and must still install CPU-only.

## When something isn't decided

If the docs leave something open, make the simplest choice consistent with the decisions and brief. Note it under "Implementer calls" at the bottom of `docs/decisions.md` with a one-line reason. If the choice would change the contract, the ownership map or the scope, ask instead.
