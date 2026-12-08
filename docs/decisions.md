# Decisions

These decisions were agreed during design on 2026-11-23. Each one gives **what** was decided and **why**. How to implement them is up to the implementer, unless a decision itself fixes it. Entries marked *(team)* were chosen by the team. Entries marked *(design call)* were proposed during design and accepted when the team approved the design.

---

## D1. Tech stack: Python package + scikit-learn/XGBoost + PyTorch + Streamlit *(team)*

**Decision:**
- A plain Python package, with dependencies in a single `requirements.txt` installed by pip.
- scikit-learn and XGBoost for the classical models; scikit-image for the handcrafted image features.
- PyTorch (CPU build) for the CNNs.
- Streamlit for the demo.

**Why:** it's the fastest route to a working demo by tomorrow, and the demo runs the same code as the experiments, so whatever is shown is what gets reported.

**Rejected:**
- *Jupyter notebooks + Gradio.* Notebooks cause merge conflicts and make results hard to reproduce.
- *FastAPI + React.* Far too much work for the timeline, with no benefit to the ML.
- *Poetry/conda.* More setup than three people need.

## D2. Work split by data type, with strict file ownership *(team: "least friction")*

**Decision:**

| Owner | Paths |
|---|---|
| P1 SAR | `radar/sar/`, `tests/test_contract_sar.py`, `results/sar/` |
| P2 Signal | `radar/signal/`, `tests/test_contract_signal.py`, `results/signal/` |
| P3 Platform & App | `radar/contracts.py`, `radar/registry.py`, `radar/core/`, `app/`, `tests/test_core.py`, `requirements.txt`, `README.md`, `.gitignore`, repo setup |
| anyone | `docs/`, one file per author or topic |

- P1 and P2 never edit `core/` or `app/`, and P3 never edits `sar/` or `signal/`.
- **One exception, on day 0 only:** P3 creates the placeholder `radar/sar/` and `radar/signal/` modules required by D3. Once the skeleton is on `main`, those folders belong to P1 and P2.
- `results/<datatype>/` holds the output of the run command. The data-type owner runs it and commits the summary tables.
- The only coupling between them is the contract (D3).
- Branches are owner-prefixed (`sar/…`, `signal/…`, `core/…`), with small, frequent PRs into `main`, and `main` always runnable.

**Why:**
- When each person owns separate folders, merge conflicts practically can't happen.
- Splitting by data type keeps each person's knowledge in one place: SAR imaging for P1, signal processing for P2.
- Everything that doesn't depend on the data type is written once, by P3.

**Rejected:** splitting by pipeline stage (features / classical / deep). Everyone would touch both data types and the same files.

**Status:** applied up to the MVP. Superseded by D17.

## D3. A shared, frozen contract between data types and the platform *(design call)*

**Decision:** one small contract module defines two things.

The **data bundle** each data type returns holds:
- train and test samples, with integer labels
- the class names
- the set of classes counted as *foe*
- optional noise-free copies of the test samples (see D9)
- per-test-sample metadata, such as SNR, aspect angle and depression angle

The **data-type interface** that `core/` and `app/` rely on provides:

| Capability | Purpose |
|---|---|
| `name` | `"sar"` or `"signal"` |
| perturbation name + list of levels | what the robustness sweep varies, and over which values |
| `load(source, seed)` | returns the data bundle; `source` selects synthetic or a real dataset |
| `features(X)` | handcrafted feature matrix for the classical models |
| `to_cnn_input(X)` | image-shaped tensor input for the CNN |
| `build_cnn(n_classes)` | the CNN for this data type |
| `perturb(X, level, seed)` | adds noise at an absolute level |
| `render(x)` | a figure of one sample, for the demo |

- P3 writes the contract first, together with **placeholder SAR and signal modules that return random data of the right shape**. All of it goes on `main` before anyone branches.
- After that the contract is **frozen**. Changing it needs all three people to agree.

**Why:**
- With the contract fixed, all three can build in parallel from minute 30.
- P3 builds the platform against the placeholders, while P1 and P2 build real data types that drop straight in.
- Real datasets later need no platform changes.

## D4. Signal data: synthetic radar waveforms, generated in code *(team)*

**Decision:**
- 8 waveform classes: **LFM, Costas, Barker, Frank, P1, P2, P3, P4**.
- Samples are complex baseband signals with randomised parameters and added white Gaussian noise.
- Training data spans **SNR −10 to +20 dB**.
- The models classify both handcrafted time-frequency features and spectrogram images.

**Why:**
- Classifying radar waveform types like these is an established research task.
- It needs no download.
- It gives exact control over SNR, which the robustness study (D9) needs.
- For the signal half, the "dummy data" is the real data, so nothing has to be swapped later.

**Rejected:** RadioML and similar downloads. They are communications-focused rather than radar, and they're very large.

## D5. SAR data: synthetic first, made to look like MSTAR, real data swapped in later *(team)*

**Decision:**
- For the MVP, SAR uses **synthetic chips** that match MSTAR's format as closely as practical: same image size, same value range and normalisation, and the same 10 class names (2S1, BMP2, BRDM2, BTR60, BTR70, D7, T62, T72, ZIL131, ZSU234).
- Each class has a distinct pattern of bright scatterers. Aspect angle and speckle noise vary, and aspect angle is recorded.
- In week 1, P1 tries real MSTAR with the standard protocol: train at 17° depression, test at 15°.
- If MSTAR proves too cumbersome, the team picks another real SAR dataset.
- Either way, real data arrives only as a new `source` in `load`. The contract, `core/` and `app/` don't change.

**Why:**
- Getting MSTAR (registration, or inconsistent mirrors) must not block tomorrow's MVP or the parallel work.
- Making the synthetic data look like MSTAR keeps the swap to a loader-only change.

## D6. Friend/Foe is a grouping of object-type classes, derived from type predictions *(design call)*

**Decision:**
- Each data type declares which of its classes are *foe*. The defaults are:
  - **SAR foe:** T62, T72, ZSU234, 2S1, BMP2. The rest are friend.
  - **Signal foe:** Costas, Frank, P3, P4. The rest are friend.
- Friend/Foe predictions and metrics come from **mapping each model's object-type prediction** through this grouping.
- A directly trained Friend/Foe classifier is an optional extra for week 2.

**Why:**
- No public dataset has Friend/Foe labels, so any Friend/Foe task is a grouping we define.
- Deriving it from type predictions is honest and costs nothing extra.
- The groupings are arbitrary, and the paper and demo must say so (see the anti-goals in the brief).

## D7. Model set: SVM, Random Forest, XGBoost, CNN, for every data type *(synopsis + design call)*

**Decision:**
- Four models for each data type:
  - **SVM** (RBF kernel, with feature scaling)
  - **Random Forest**
  - **XGBoost**
  - one **small CNN**, defined by each data type
- The three classical models are shared across data types and trained on that data type's handcrafted features:
  - **SAR:** HOG, GLCM texture and intensity statistics
  - **Signal:** instantaneous frequency/phase, spectral and envelope statistics, higher-order moments
- The CNN for SAR takes image chips. The CNN for signals takes spectrograms.
- One generic training loop, owned by P3, trains whichever CNN a data type provides.

**Why:**
- This model set matches the synopsis.
- Writing the classical models and the training loop once in `core/` avoids duplicate code.
- Keeping each CNN's architecture with its data type lets P1 and P2 tune their own models without touching shared code.
- The models are small so everything runs on CPU.

## D8. Evaluation, outputs and reproducibility *(synopsis + design call)*

**Decision:**
- A single command-line run trains and evaluates any chosen data type, models and data source. It saves:
  - the trained models
  - per-model metrics: accuracy, macro precision/recall/F1, the per-class report, Friend/Foe accuracy/precision/recall/F1, training time and inference time
  - confusion matrices for object type and for Friend/Foe
  - a summary table per data type
  - robustness results (D9): accuracy and Friend/Foe accuracy per model per noise level, plus the per-aspect (SAR) or per-SNR (signal) breakdown
- Trained models and raw outputs are gitignored. Summary tables, including the robustness tables, are committed.
- Everything random is seeded.
- **Day-to-day and MVP runs use one fixed seed. Final paper numbers use several seeds (default 3), reported as mean ± std.**

**Why:**
- The synopsis names these metrics.
- Producing results automatically means the paper's tables and figures can be regenerated at any time.
- Several seeds are needed to say honestly that one model beats another. They're too slow for every run, so they're used only for final numbers.

## D9. Robustness study is the paper's hook *(design call)*

**Decision:**
- Every model is evaluated on the test set at a range of noise levels:
  - **SNR** for signals
  - **speckle strength** for SAR
- Results are broken down by aspect angle for SAR and by SNR for signals.
- For synthetic data, the bundle keeps **noise-free copies of the test samples**, and each noise level is applied to those clean copies, so the level is absolute.
- For real data with no clean copy, noise is added on top of the real samples, and that's reported as "added noise".
- **Both data types train across their full noise range**, so their robustness curves are comparable.
- The demo's "generate a sample of class C at noise level L" uses the same mechanism: take a clean test sample of class C and apply level L. The contract therefore needs no separate generate function.

**Why:**
- "SVM vs CNN on MSTAR" has been published many times. Robustness to noise and aspect angle, already named in the synopsis, gives the paper its own contribution.
- Clean copies are needed because noise can only be added, never removed. Without them the high-SNR end of the curve couldn't be produced.

## D10. Demo: three Streamlit pages, load-only *(team: MVP without frills)*

**Decision:**
- A sidebar picks the data type. Three pages:
  1. **Predict:** pick a random test sample, or generate one of a chosen class at a chosen noise level. The page shows the sample and a table of each model's predicted class, confidence and Friend/Foe, alongside the true label.
  2. **Compare Models:** the summary table, a metric bar chart and confusion matrices.
  3. **Robustness:** accuracy-vs-noise curves, one line per model.
- The app only loads saved models and results. If they're missing, it says which run command to execute.

**Why:**
- The team asked for an MVP that shows every feature with no extra polish.
- A load-only app is fast, can't drift from the reported results, and keeps P3's app independent of training time.

## D11. Synthetic-first everywhere; real data only through `load(source=…)` *(team)*

**Decision:** all development and the MVP run on synthetic data. Real datasets are added later as new sources in each data type's `load`, and nothing else changes.

**Why:** the team wants fast progress now, without depending on datasets, and wants real data to be a drop-in replacement. If a chosen real dataset doesn't work out, the team will pick another one, and only the loader changes.

## D12. Contract v2: experimental protocols (splits) are first-class *(user, 2026-12-07)*

**Decision:**
- `load(source, seed, split="standard")`. Each data type declares `splits: {source: [split, ...]}`, with `"standard"` first.
  - An unknown source or split raises `ValueError`.
  - A known source whose files are missing raises `FileNotFoundError`, naming the folder and how to get the data.
- New, all defaulted, so v1 code keeps working:
  - `foe_note` per source, shown in the app and the report
  - `feature_groups`, column ranges for ablations
  - `DataBundle.meta_train`
  - `DataBundle.source_note`
- The data type does the splitting itself, because only it can keep noise-free copies and domain labels lined up. The platform records the split in every result.
- Real data lives in `data/` (gitignored), overridable with `$RADAR_DATA` (`radar/datadir.py`).

**Why:**
- The user asked for the most rigorous option.
- One protocol, for example holding out unseen aspect angles, then runs identically on synthetic and real data, so the results are comparable.

**Rejected:**
- One source name per experiment, which hides the protocol.
- Re-partitioning in `core/`, which would need clean copies of the training samples and domain knowledge.

---

## D13. Real SAR sources *(user, 2026-12-07)*

**Kaggle MSTAR (`mstar_kaggle`):**
- **Source:** <https://www.kaggle.com/datasets/atreyamajumdar/mstar-dataset-8-classes> (needs a Kaggle login), unzipped into `data/mstar_kaggle8/` so that `Padded_imgs/<CLASS>/*.JPG` exists. It is 368×368 RGB JPEGs, 469 MB.
- **Cleaning:**
  - The 2,047 `* (copy).JPG` files are dropped. They are byte-exact duplicates that pad out BTR_60, T62 and ZIL131, and they would leak across train and test.
  - MD5 deduplication is a second guard.
  - Unreadable files are skipped with a warning and counted in the source note.
- **SLICY is dropped.** It's a calibration reflector, not a vehicle, and its chips are visibly lower-resolution, so a model could recognise it from image quality alone. That leaves 6,149 chips in 7 classes: 2S1 1164, BRDM_2 1415, BTR_60 451, D7 573, T62 572, ZIL131 573, ZSU_23_4 1401.
- **Preprocessing:** grey channel, centre 50% crop (the target stays inside it, checked visually per class), resized to 64×64, scaled to [0, 1].
  - The preprocessed array is cached in `data/mstar_kaggle8/.argus_cache.npz`, keyed by the file list. The first load takes about 85 s, a cached one under 1 s.
- **Split:** `standard`, stratified 75/25 and seeded. There's no angle metadata, so no angle protocols. Noise robustness is "added noise" on top of the real chips (D9).
- **Friend/Foe:** T62, ZSU_23_4 and 2S1 are foe; the rest are friend. This follows D6 where the classes overlap, and it's arbitrary.
- **Known caveat for the report:** MSTAR backgrounds differ in brightness by class, a known acquisition bias. The JPEG version is also upscaled and compressed.

**SAMPLE (`sample`):**
- **Source:** <https://github.com/benjaminlewis-afrl/SAMPLE_dataset_public> (public; AFRL, Lewis et al.).
- **Setup:**
  - `git clone https://github.com/benjaminlewis-afrl/SAMPLE_dataset_public data/sample`
  - then delete `data/sample/.git` and `data/sample/mat_files`, which takes 3 GB down to 83 MB
  - Only `png_images/qpm/{real,synth}/<class>/*.png` (128×128) is used.
- **Contents:** 1,345 measured MSTAR chips and 1,345 simulated twins in 10 classes (2S1, BMP2, BTR70, M1, M2, M35, M548, M60, T72, ZSU23). Aspect 10–79° and depression 14–17° are parsed from the filenames. Chips are resized to 64×64.
- **Protocols (splits):**
  - `standard`: the MSTAR-style depression protocol. Train on measured chips at 17°, test on measured chips at 14–16°; 539 / 806.
  - `sim2real`: train on all simulated chips, test on all measured chips; 1345 / 1345. This is SAMPLE's intended benchmark: does a model trained on simulated chips transfer to measured ones?
  - `aspect_holdout`: train on measured chips at aspect < 45°, test at the unseen ≥ 45°; 791 / 554. It mirrors the synthetic `aspect_holdout` (train 0–180°, test 180–360°), so the synopsis's "robustness to aspect angle" is measured the same way on synthetic and real data.
- **Split mechanics:**
  - The splits are fixed, so seeds vary only model initialisation and training order. That's the honest variance for a fixed benchmark split.
  - A split that leaves a class empty raises `ValueError`, naming the class.
  - The SVM's calibration folds shrink to the smallest class (minimum 2), so small splits still train.
- **Friend/Foe:** 2S1, BMP2, T72 and ZSU23 are foe; BTR70, M1, M2, M35, M548 and M60 are friend. This follows D6 for the shared classes (BTR70 is friend in D6) and is arbitrary.

**Rejected:**
- IEEE DataPort's 10-class MSTAR, which needs a subscription.

---

## D14. Signal realism: the DeepRadar protocol, T-codes, receiver impairments *(user, 2026-12-07)*

**Decision:**
- The signals stay generated: the public DeepRadar set is 12 GB, which is too large. The generator now follows the **DeepRadar protocol** (arXiv 2305.03192), and the app and report say so plainly:
  - LPI modulation classes with randomised pulse parameters
  - 1024 complex samples
  - SNR −10 to +20 dB
- **Classes:** T1–T4 polytime codes are added, making 12. Each has k ∈ {4, 5, 6} segments and n ∈ {2, …, 6} phase states; T3 and T4 draw Δf ∈ U(0.05, 0.3) cycles/sample; the pulse is 256–896 samples. **Foe** adds T1 and T3: Costas, Frank, P3, P4, T1, T3. This is an arbitrary grouping (D6).
- **Receiver impairments** are applied to every generated signal before AWGN:
  - oscillator phase noise: a random walk with per-sample σ ∈ U(0, 0.01) rad
  - 2–3-tap multipath: delays 1–10 samples, gains 0.1–0.4, random phase
  - IQ imbalance: gain up to 10%, phase up to 5°
  - DC offset: up to 0.05
  - The noise-free test copy therefore means "impaired, no AWGN". The robustness sweep varies AWGN only, so SNR stays exact.
- **New protocol `snr_holdout`:** train only at SNR 5–20 dB, test across −10 to +20 dB. Does a model trained in good conditions survive bad ones?

**Why:** the evaluators should see benchmark-grade signals, not ideal math, and the exact-SNR control that the robustness study (D9) relies on must be kept.

**Rejected:**
- DeepRadar itself (12 GB).
- RadarML (unknown size and format, no time to vet).

---

## D15. GPU when available, CPU always works *(user, 2026-12-07)*

**Decision:**
- CNNs train on `radar.core.device.device()`:
  - `$RADAR_DEVICE` if it is set (for example `cpu` or `cuda:0`)
  - otherwise CUDA when available
  - otherwise the CPU
- Training returns the model on the CPU, and saved models are always CPU tensors, loaded with `map_location="cpu"`. The app never needs a GPU.
- **XGBoost follows the same policy:** `device="cuda"` when available, with `max_bin=64`. After fitting it is switched to `device="cpu"`, so predictions and saved models never need a GPU.
  - Measured on synthetic SAR (2,000 chips, 1,778 HOG features): 11 s instead of 66 s, at the same accuracy (0.832 vs 0.835).
  - Without this, the 3-seed final run with ablations would take hours.
- For reproducibility, seeds plus `cudnn.deterministic=True` and `benchmark=False`. GPU and CPU runs may differ in the last digits, and each run records its device in `metrics.json`.
- **Environment divergence:**
  - `requirements.txt` stays pinned to the CPU build, torch 2.15.0.
  - The development laptop's `.venv` replaces it with `torch==2.14.1` from `https://download.pytorch.org/whl/cu130`; 2.14.1 is the newest CUDA build for Python 3.14 at the time. The exact command is in the README.

**Why:** the user has an RTX 3050 and wants local runs. The GPU makes 3-seed CNN runs fast, while rule 7 (CPU only must work) still holds.

## D16. Multi-seed outputs and results layout *(design 2026-12-07)*

**Decision:**
- **Final numbers:** seeds 0 1 2, reported as mean ± std (population std, ddof 0, so a single seed gives std 0, never NaN). `python -m radar.core.run --final` runs every data type × source × protocol with those seeds, then regenerates the figures and `results/REPORT.md`.
- **Layout:** `results/<data>/<source>/<split>/` holds:
  - `summary.csv`, `robustness.csv` and `breakdown.csv` (each metric column plus `<metric>_std`)
  - `ff_direct.csv` and `ablation.csv` (standard protocol only)
  - `metrics.json`
  - `seed<k>/` with the per-seed tables
  - Models go in `models/<data>/<source>/<split>/seed<k>/`, with the direct Friend/Foe models in `ff/`.
- **`metrics.json`** (committed) carries everything the app and report need without the raw folders:
  - class names, Friend/Foe classes and notes, source note, train/test counts
  - perturbation and the added-noise flag
  - seeds, device, git commit, package versions, wall time
  - the seed-0 confusion matrices and per-class reports
  - It replaces the spec's separate `run.json`.
- **The split-level breakdown pools every seed's test samples** and bins them once, rather than averaging per-seed bins that differ when synthetic data is regenerated.
- **Committed vs ignored:**
  - committed: summaries, figures, `REPORT.md`
  - ignored: per-seed `raw/` folders, `models/` and `data/`
  - On a clean clone, Home, Compare and Robustness work from committed files. Predict needs the local models (and data, for real sources).
- **The app loads seed 0's models.**
- A run clears its own split's results and models first, so no stale seed folders survive.

**Why:** D8 asked for multi-seed final numbers and automatic, paper-ready outputs. This layout makes each protocol self-describing and reproducible from one command.

## D17. One editor after the MVP; ownership is agreed again when work runs in parallel *(user, 2026-12-07; recorded 2026-12-08)*

**Decision:**
- From the MVP to the final evaluation, one person (Ananth G Karanth) edited the whole repo, across all of D2's owner paths.
- When several people work in parallel again, they agree on file ownership before starting. D2's split by data type is the default.
- Rules that do not depend on ownership still apply in full: the frozen contract (changes need everyone's agreement), reproducibility, load-only app, synthetic first, Friend/Foe as a grouping, and CPU support.

**Why:** the D2 split existed to avoid merge conflicts between three parallel editors. With one editor it only added friction. The handover in `docs/HANDOVER.md` makes the repo the source of truth for whoever continues.

---

## Left to the implementer

- CNN layer sizes, learning rates, epochs and early stopping (within the CPU budget).
- Feature parameters (HOG cell size, GLCM distances and angles, STFT window).
- Parameter ranges for each waveform class, and the exact synthetic SAR scatterer patterns.
- Dataset sizes per class, as long as training stays within minutes on CPU.
- Streamlit layout details.
- Whether to add a direct Friend/Foe classifier (week 2).

## Implementer calls

*Record each choice made while building: date, decision, one-line reason.*

- 2026-11-23: The contract is an abstract base class `DataType` plus a `DataBundle` dataclass in `radar/contracts.py`. A missing method fails at import time, and one shared test checks every data type.
- 2026-11-23: `radar/registry.py` is a dict from name to `DataType` instance. It is the only place `core/` and `app/` find data types.
- 2026-11-23: The run command is `python -m radar.core.run` (inside P3's `radar/core/`). It writes to `results/<datatype>/<source>/` and `models/<datatype>/<source>/`. `models/` is gitignored.
- 2026-11-23: Friend/Foe confidence is the confidence of the type prediction, mapped through D6. SVM uses `probability=True` so it can report one.
- 2026-11-23: For real data with no clean test copies, the demo's "generate at level L" adds noise to a real test sample and labels it "added noise" (D9).
- 2026-11-23: P1 picks the SAR speckle training range and sweep levels (D9 left them open).
- 2026-11-24: SAR CNN uses 4 conv blocks (32-64-128-128) on log-scaled, per-chip standardised chips. 3 blocks on raw chips underfit (43% test acc), and this gets ~93% within the CPU budget.
- 2026-11-24: Signal features add an instantaneous-frequency track (STFT peak-frequency trajectory: slope, curvature, steps) and a carrier-removed phase-step histogram to the global statistics. The global statistics alone could not separate the polyphase codes (~34% classical acc); with these ~75-84%. A pooled raw spectrogram was tried and left out, so classical models stay on handcrafted features (D7).
- 2026-12-07: SVM calibration folds shrink to min(5, smallest training class), raising an error below 2. Small protocol splits and quick runs otherwise crash.
- 2026-12-07: The Kaggle chips are cropped to their centre 50% before resizing to 64. Every class's target sits inside the crop (checked visually).
- 2026-12-07: Direct Friend/Foe and the ablations run on the `standard` protocol only. They answer model questions, not protocol questions, and this saves about half the final-run time.
- 2026-12-07: XGBoost uses `max_bin=64` and the GPU when available (D15): 6× faster at the same accuracy.
- 2026-12-08: SVM calibration folds are shuffled (`StratifiedKFold(shuffle=True, random_state=0)`). Every loader returns rows ordered by class, so sklearn's default unshuffled folds held out whole object classes. On the binary Friend/Foe task that inverted the Platt sigmoid: the direct SVM scored 0.27 on synthetic SAR, against 0.74 after the fix. All numbers were regenerated with `--final` after the fix.
