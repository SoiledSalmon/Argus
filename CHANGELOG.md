# Changelog

Notable changes by milestone. Dates are when the work merged into `main`. Numbers are object-type test accuracy unless stated. Decision numbers (Dn) refer to [docs/decisions.md](docs/decisions.md).

## [1.0.0] - 2026-12-08: final evaluation

### Added
- **Contract v2 (D12):** evaluation protocols (`split`) are a first-class `load()` parameter. Data types declare their supported `splits`, per-source Friend/Foe notes, feature groups, training metadata and a source description.
- **Real SAR data (D13):**
  - **Kaggle MSTAR:** 7 vehicle classes and 6,149 unique chips, after dropping 2,047 byte-identical copies and the SLICY target.
  - **SAMPLE:** measured and simulated chips with depression and aspect angles. Protocols: `standard` (train 17°, test 14–16°), `sim2real` and `aspect_holdout`.
- Synthetic SAR `aspect_holdout` protocol, and signal `snr_holdout` protocol.
- **Signal realism (D14):**
  - T1–T4 frequency codes, for 12 waveform classes
  - receiver impairments (phase noise, multipath, IQ imbalance, DC offset)
  - DeepRadar-style parameter ranges
- **GPU support (D15):** CNNs and XGBoost use CUDA when available (`RADAR_DEVICE` overrides). Models are always saved for the CPU.
- **Multi-seed results (D16):**
  - seeds 0 1 2, mean ± std
  - per-split `metrics.json` with provenance (device, git commit, versions, wall time)
  - the split-level breakdown pools all seeds' test samples
- A direct Friend/Foe classifier for every model, compared with Friend/Foe derived from the type prediction.
- Feature-group ablations for the classical models.
- `python -m radar.core.report`: paper figures (PNG and PDF) and `results/REPORT.md`, with generalisation gaps and limitations, generated only from saved results.
- `python -m radar.core.run --final`: one command reproduces every reported number.
- **App:**
  - dataset cards on an Overview page
  - mean ± std tables
  - confusion matrices
  - direct Friend/Foe column
  - top-3 chart
  - ablations and protocol comparison
  - a pinned light theme, readable labels and wide layout
- Docs: demo script, architecture, handover, contributing guide, this changelog.

### Fixed
- **SVM calibration folds are now shuffled.** Class-ordered rows inverted the Platt sigmoid on the binary Friend/Foe task. Direct Friend/Foe SVM: 0.27 → 0.72 (synthetic SAR) and 0.68 → 0.84 (SAMPLE). All results were regenerated.
- The SAMPLE loader skips and counts unreadable PNGs instead of aborting a run.
- SVM calibration folds shrink for small classes, so small protocol splits and quick runs train.
- Predict now says the models are missing, not the results, on a fresh clone. The "Pick another sample" button shows on first load.

### Final numbers (CNN, mean of 3 seeds)
- Synthetic SAR: standard 0.948, unseen aspects 0.417
- Kaggle MSTAR: 0.983
- SAMPLE: standard 0.951, unseen aspects 0.785, sim→real 0.361
- Signals: standard 0.764, unseen SNRs 0.663

See `results/REPORT.md` for everything else.

## [0.1.0] - 2026-11-24: MVP review checkpoint

### Added
- Project brief, decisions D1–D11, and a frozen `DataType`/`DataBundle` contract with a registry.
- **Synthetic SAR:** MSTAR-style chips (10 classes), speckle, HOG/GLCM/intensity features, and a 4-block CNN (CNN 0.43 → 0.93 after log-standardised input).
- **Synthetic signals:** 8 waveform classes, AWGN at an exact SNR, and time-frequency features. Instantaneous-frequency and phase-step features raised the classical models from ~0.34 to ~0.80.
- SVM, Random Forest, XGBoost and CNN for every data type.
- A run command, noise-robustness sweep and metadata breakdowns.
- A load-only Streamlit demo: Predict, Compare Models, Robustness.

### Fixed
- `--quick` writes to a temporary folder, never the real results.
- Each run replaces its saved models. The app reloads models when they change, and shows the run command for stale models.
- SVM confidences come from `CalibratedClassifierCV`, because `SVC(probability=True)` is deprecated.
