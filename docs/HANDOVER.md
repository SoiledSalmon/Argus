# Handover: where the project stands and how to continue

Written 2026-12-08, after the final evaluation run. If you are picking this project up, read this first, then [architecture.md](architecture.md). Everything you need is in the repo. Nothing important lives only in someone's head or chat history.

## 1. Status in one paragraph

Every goal in [brief.md](brief.md) is met, end to end:
- two data types (SAR and radar waveforms)
- three SAR sources, two of them real (Kaggle MSTAR and SAMPLE)
- four models, eight evaluation protocols and three seeds
- a direct Friend/Foe classifier and feature-group ablations
- a generated report with paper figures, and a polished load-only demo

`main` is runnable, and `pytest` passes (123 tests, ~8 min). Every number in [results/REPORT.md](../results/REPORT.md) comes from `python -m radar.core.run --final`, run on 2026-12-08 after the SVM calibration fix `00a3c59`. Each `metrics.json` records the HEAD commit at the moment it was written. Three hashes appear (`748b85d`, `d4318af`, `1421ad8`) because docs, app and test commits landed during the run; none of them changed a computed number.

## 2. Your first hour

1. Follow the README's *Quick start*: venv, `pip install -r requirements.txt`, then `pytest`.
2. Run `streamlit run app/app.py`. Overview, Compare and Robustness work immediately from the committed results.
3. Train local models for Predict: `python -m radar.core.run --data all --source synthetic --split all --seeds 0` (minutes on CPU).
4. Optional: download the real datasets (README, *Real datasets*) and run `python -m radar.core.run --data sar --source all --split all --seeds 0`.
5. Read [decisions.md](decisions.md) D1–D16. They are settled; change one only by adding a new decision that supersedes it.

## 3. What was built, by milestone

| Date | Milestone | Highlights |
|---|---|---|
| 2026-11-23 | Day 0 | Brief, decisions D1–D11, frozen contract, per-owner plans (P1 SAR, P2 Signal, P3 Platform) |
| 2026-11-24 | MVP review | Synthetic SAR and signals, 4 models, run command, 3-page demo, single seed |
| 2026-12-07/08 | Final | Contract v2 with protocols (D12); Kaggle MSTAR and SAMPLE (D13); 12-class waveforms with impairments (D14); GPU support (D15); multi-seed layout and report (D16); direct Friend/Foe; ablations; app polish |

[CHANGELOG.md](../CHANGELOG.md) has the detail. The design documents behind each phase are in `docs/superpowers/`, listed in [docs/README.md](README.md).

## 4. Known issues and open questions

These were found in the final review and deliberately not fixed before the deadline. None of them affects a reported number.

| # | Issue | Where | Suggested fix |
|---|---|---|---|
| 1 | `--source all --split sim2real` and `--data all --source sample` error out instead of skipping combinations that don't exist. `--final` (all/all/all) is unaffected. | `radar/core/run.py` `combos()` | Skip a missing split or source when the other axis is `all`; error only if nothing is left |
| 2 | If `data/mstar_kaggle8/` has class folders but no readable images, `load_kaggle` raises a bare `ValueError` from `np.stack`, not the download instructions | `radar/sar/real.py` `load_kaggle` | `if not X: raise _missing(...)`, as `load_sample` does |
| 3 | Kaggle MSTAR class sizes differ: 2S1, BRDM_2 and ZSU_23_4 have about 2–3× the chips of the others, probably extra depression-angle sets. There is no metadata to confirm it, so it may be a class-correlated acquisition cue. | data provenance | Find the original MSTAR file lists. Better: use a source with angle metadata (see next steps). |
| 4 | GPU runs set cuDNN deterministic but not `torch.use_deterministic_algorithms`, so a CNN number can differ in the last digit between machines. CPU vs GPU also differ slightly (accepted in D15). | `radar/core/deep.py` | Turn on deterministic algorithms if exact cross-machine equality matters |
| 5 | The direct Friend/Foe CNN is weak on synthetic SAR (0.63 vs 0.96 derived). It is a genuine result (each Friend/Foe side is a union of very different vehicles), but not investigated further. | `radar/core/ffdirect.py` | Try more epochs or class-balanced sampling if direct Friend/Foe matters |

The limitations stated to readers are at the end of `results/REPORT.md`:
- Friend/Foe is a grouping we define
- the waveforms are generated
- Kaggle's random split is optimistic
- the aspect holdouts differ in difficulty

## 5. Suggested next steps (most valuable first)

1. **The standard MSTAR SOC protocol** (train 17°, test 15°, 10 classes) on a source with angle metadata, such as the IEEE DataPort MSTAR release, which needs an account. This makes the real-data numbers comparable with the literature. It is a new `source`; see *How to extend* in architecture.md.
2. **Real waveform recordings.** The full DeepRadar dataset is 12 GB. A small real subset, as a new signal `source`, would remove the main "it's synthetic" caveat.
3. **Close the sim→real gap.** SAMPLE `sim2real` is the hardest protocol (best 0.36). Try training-time augmentation (speckle, clutter, blur) or mixing a few measured chips into training, and report it as a new protocol.
4. **A paper.** `results/figures/*.pdf` and `REPORT.md` are ready to drop into a draft. The robustness and protocol-gap story is the contribution (D9).
5. Fix known issues 1–2 above (small, with tests).

Every change that moves a reported number ends with `python -m radar.core.run --final`, which takes about 1.5 h on an RTX 3050 and much longer on CPU. Commit the regenerated `results/`, and add a line to `docs/decisions.md`.

## 6. Gotchas (learned the hard way)

- **Keep the machine awake for `--final`.** The run clears each split's results before recomputing it. If a laptop sleeps mid-run, the run just pauses, but an interrupted run leaves that split empty until you rerun it (or `git checkout results/` to restore the committed copy).
- **Windows text encoding:** set `PYTHONUTF8=1`. Without it, Python writes cp1252, and `±`/`°` in `decisions.md` and the results get mangled. The repo uses LF line endings; git may warn about CRLF conversion, which is harmless.
- **"Invalid argument" when saving a figure on Windows** usually means something (an image viewer, a preview, an antivirus) has the PNG open. Close it and rerun `python -m radar.core.report`.
- **The first Kaggle load takes about 1.5 min**, then it's cached at `data/mstar_kaggle8/.argus_cache.npz`. Delete that file if you change the loader's preprocessing.
- **The app caches models** by file timestamp, so a new run is picked up automatically. If the app looks stale, use *Clear cache* in the Streamlit menu.
- **Rows arrive ordered by class** from every loader. Any new cross-validation must shuffle, or it holds out whole classes. That exact bug inverted the SVM's calibration until 2026-12-08 (see the last implementer call in decisions.md).
- `.claude/launch.json` is a dev-server config for the Claude Code desktop app (`argus-demo` = Streamlit on port 8501). It is harmless if you don't use that tool.

## 7. How we work

- [CLAUDE.md](../CLAUDE.md) holds the always-on project rules:
  - reproducibility
  - the app never trains
  - synthetic first
  - Friend/Foe disclaimers
  - CPU must work
- AI assistants read it automatically, and humans should too.
- [CONTRIBUTING.md](../CONTRIBUTING.md) covers branches, tests, decision records and commit style.
- The strict per-person file ownership of D2 applied up to the MVP. Since then the whole repo has been edited by one person. Agree on a split again if several people work in parallel; D2's split by data type still works well.
