# Final Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** turn the synthetic, single-seed MVP into the finished project:
- real SAR data
- experimental protocols (splits)
- multi-seed mean ± std
- direct Friend/Foe
- ablations
- realistic waveforms
- GPU support
- paper figures and a report
- a polished app

**Architecture:**
- **Contract v2** adds `split` to `load` and per-source metadata. Data types own their sources and splits.
- **`radar/core/`** runs the seeds × models matrix per (data, source, split), aggregates mean ± std, and writes committed CSVs plus a split-level `metrics.json`.
- **The report module** turns those into figures and `REPORT.md`.
- **The Streamlit app** only reads results and saved models.

**Tech stack:** Python 3.14, numpy, scipy, pandas, scikit-learn, xgboost, scikit-image, PyTorch (CPU pin; CUDA locally), matplotlib, Streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-final-completion-design.md`. Read it alongside this plan.

## Global Constraints

- **Branch:** all work on `core/final`; merge to `main` in Task 17. Every task ends with `pytest` passing (rule 8).
- **Seeding:** every source of randomness is seeded. Final numbers use seeds `0 1 2`, reported as mean ± std.
- **Run command only:** every reported number comes from `python -m radar.core.run`. `--final` reproduces everything.
- **The app never trains.**
- **CPU must work.** CUDA is used when available, and `RADAR_DEVICE=cpu` forces CPU. Models are saved as CPU tensors.
- **Friend/Foe is a documented grouping.** Each source has a `foe_note` that says it's arbitrary and follows D6. It never claims origin-based logic.
- **Data lives in gitignored `data/`; overridable with `RADAR_DATA`.**
  - Kaggle: `data/mstar_kaggle8/Padded_imgs/<CLASS>/*.JPG`
  - SAMPLE: `data/sample/png_images/qpm/{real,synth}/<cls>/*.png`
- **Missing data never crashes:**
  - the loader raises `FileNotFoundError`, naming the folder and the download step
  - `run` skips with a message, and exits non-zero only if nothing ran
  - the app shows how to get the data
- **Standing rule:** every environment, version, config or data-prep divergence goes into README setup (with the exact command) and `docs/decisions.md` in the same task.
- **Commit trailer:** `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
- **Test command:** `.venv/Scripts/python -m pytest -q`

## Review Focus

1. **Data present for one source but missing for another, while results exist for both:** Compare and Robustness render from committed files, and Predict shows the download step. Covered by Task 14, `test_pages_render_without_data`.
2. **A corrupt or unreadable image in a real dataset:** skipped with a warning and counted in `source_note`; never a crash. Covered by Task 6, `test_kaggle_skips_corrupt_file`.
3. **A split that leaves a class with no test or train samples** (tiny data, a quick subsample): a clear `ValueError` naming the class and split. Covered by Task 7, `test_split_missing_class_raises`.
4. **A single seed:** every std column is `0.0`, never NaN. Covered by Task 3, `test_aggregate_single_seed_std_zero`.
5. **Stale old-layout folders** (`results/sar/synthetic/summary.csv` with no split folder): the sidebar lists only folders that contain `metrics.json`. Covered by Task 5, `test_pick_ignores_dirs_without_metrics`.

---

## Phase 0: Setup

### Task 1: GPU device policy and environment docs

**Files:**
- Create: `radar/core/device.py`
- Modify: `radar/core/deep.py`, `radar/core/models.py` (`load_models`: `map_location="cpu"`), `README.md`, `docs/decisions.md`
- Test: `tests/test_core.py`

**Interfaces:**
- Produces:
  - `device() -> torch.device`: `RADAR_DEVICE` if set, else `cuda` if available, else `cpu`.
  - `train_cnn(...)`: same signature; trains on `device()` and returns the model **on CPU** in eval mode.
  - `cnn_proba` runs on whatever device the model is on (CPU after training or loading).

- [ ] **Step 1: Install CUDA torch into the local venv**

  Run: `.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130`, then `.venv/Scripts/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"`.

  Expected: `2.14.1+cu130 True`. If the wheel doesn't install or CUDA is False, reinstall `-r requirements.txt` and record "CPU only on this machine" in the decision below. Then continue.

- [ ] **Step 2: Write the failing tests**

```python
def test_device_env_override(monkeypatch):
    from radar.core.device import device
    monkeypatch.setenv("RADAR_DEVICE", "cpu")
    assert device().type == "cpu"

def test_train_cnn_returns_cpu_model():
    y = (np.arange(40) % 2).astype(np.int64)
    X = (np.random.default_rng(0).normal(size=(40, 1, 8, 8)) + y[:, None, None, None]).astype(np.float32)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(2, 2))
    m = train_cnn(net, X, y, seed=0, max_epochs=2)
    assert all(p.device.type == "cpu" for p in m.parameters()) and not m.training
```

- [ ] **Step 3: Run them.** `pytest tests/test_core.py -k "device or cpu_model" -v`. Expected: FAIL (no module `radar.core.device`).

- [ ] **Step 4: Implement `device()` and move training to it.**
  - Batches go to the device inside the loop.
  - The validation tensors move once.
  - At the start of `train_cnn`, set `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`.
  - Return `model.cpu().eval()`.
  - Make `load_models` use `torch.load(..., map_location="cpu", weights_only=True)`.

- [ ] **Step 5: Run the full suite.** `pytest -q`. Expected: all pass. Run `RADAR_DEVICE=cpu pytest -q -k cnn` as well.

- [ ] **Step 6: Document.**
  - **README setup:** Python 3.14 tested, and the optional GPU install command from Step 1.
  - **`docs/decisions.md` D15 (GPU device policy):** CUDA when available, `RADAR_DEVICE` override, CPU-saved models, the cudnn deterministic flags; CPU and GPU runs may differ in the last digits, and the device is recorded in `metrics.json`; the local venv uses torch 2.14.1+cu130 while `requirements.txt` stays CPU-pinned at 2.15.0.

- [ ] **Step 7: Commit.** `git commit -am "feat(core): CUDA when available, CPU-saved models; document GPU setup (D15)"`

---

## Phase 1: Contract v2 and results layout

### Task 2: Contract v2

**Files:**
- Create: `radar/datadir.py`
- Modify: `radar/contracts.py`, `radar/sar/__init__.py`, `radar/signal/__init__.py`, `tests/test_core.py`

**Interfaces:**
- Produces:
  - `DataBundle` gains `meta_train: dict[str, np.ndarray] = field(default_factory=dict)` and `source_note: str = ""`.
  - `DataType` gains class attributes `splits: dict[str, list[str]]` (source → splits, `"standard"` first), `foe_note: dict[str, str]` and `feature_groups: dict[str, slice]`.
  - `load(self, source="synthetic", seed=0, split="standard") -> DataBundle`:
    - an unknown source or split raises `ValueError`
    - a known source whose files are missing raises `FileNotFoundError`
  - `radar/datadir.py`: `data_dir() -> Path`, which is `$RADAR_DATA` or `<repo>/data`.

- [ ] **Step 1: Write the failing tests** (in `test_core.py`, parametrised over `DATA_TYPES` like the existing `dtb` fixture)

```python
def test_contract_v2_attributes(dtb):
    dt, b = dtb
    for src, sp in dt.splits.items():
        assert sp[0] == "standard" and src in dt.foe_note and "arbitrary" in dt.foe_note[src].lower()
    assert isinstance(b.source_note, str) and b.source_note

def test_unknown_split_raises(dtb):
    dt, _ = dtb
    with pytest.raises(ValueError):
        dt.load("synthetic", seed=0, split="bogus")

def test_data_dir_env(monkeypatch, tmp_path):
    from radar.datadir import data_dir
    monkeypatch.setenv("RADAR_DATA", str(tmp_path))
    assert data_dir() == tmp_path
```

- [ ] **Step 2: Run them.** `pytest tests/test_core.py -k "v2 or split_raises or data_dir" -v`. Expected: FAIL.

- [ ] **Step 3: Implement.**
  - Add the fields to the contract, with the docstring "Contract v2 (D12)".
  - Both data types set:
    - `splits = {"synthetic": ["standard"]}`
    - `foe_note`, using the D6 wording plus "arbitrary grouping"
    - `feature_groups = {}` (Task 11 fills it)
    - `source_note` in `load`
  - Both validate the split.

- [ ] **Step 4: Run the full suite.** Expected: all pass.

- [ ] **Step 5: Commit.** `git commit -am "feat(contract): v2 adds split, splits, foe_note, feature_groups, meta_train, source_note (D12)"`

### Task 3: Multi-seed aggregation (pure functions)

**Files:**
- Create: `radar/core/aggregate.py`
- Modify: `radar/core/robustness.py` (stable breakdown bins)
- Test: `tests/test_aggregate.py`

**Interfaces:**
- Produces:
  - `mean_std(frames: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame`. Groups the concatenated per-seed frames by `keys`. For every other numeric column `c`, it outputs `c` (the mean) and `c_std` (population std, `ddof=0`). Group order follows the first frame's row order.
  - `breakdown(bundle, preds)`: bin edges computed over `[floor(min/5)*5, ceil(max/5)*5]`. With ≤ 8 unique values, there is one bin per unique value. Otherwise there are 8 equal bins. This keeps the bins identical across seeds.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd
from radar.core.aggregate import mean_std

def test_aggregate_mean_and_std():
    a = pd.DataFrame({"model": ["svm", "cnn"], "accuracy": [0.8, 0.9]})
    b = pd.DataFrame({"model": ["svm", "cnn"], "accuracy": [0.6, 0.9]})
    out = mean_std([a, b], ["model"])
    assert out.model.tolist() == ["svm", "cnn"]
    assert np.allclose(out.accuracy, [0.7, 0.9]) and np.allclose(out.accuracy_std, [0.1, 0.0])

def test_aggregate_single_seed_std_zero():
    a = pd.DataFrame({"model": ["svm"], "level": [0.5], "accuracy": [0.8]})
    out = mean_std([a], ["model", "level"])
    assert out.accuracy_std.tolist() == [0.0] and not out.isna().any().any()

def test_breakdown_bins_stable_across_seeds():
    from radar.core.robustness import breakdown
    # two "seeds" with different aspect draws over 0..360 must give the same bin edges
    ...  # build two bundles via dataclasses.replace with meta_test aspect from rng(0)/rng(1); compare bin_lo sets
```

  Write the third test fully. Use `DATA_TYPES["sar"].load("synthetic", 0)`, subsampled. Replace `meta_test["aspect_deg"]` with `np.random.default_rng(s).uniform(0, 360, n)` for `s` in `0, 1`. Assert that `set(bin_lo)` is equal for both.

- [ ] **Step 2: Run them.** `pytest tests/test_aggregate.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `mean_std` and the stable bins.**
- [ ] **Step 4: Run them.** Expected: PASS. Then run the full suite.
- [ ] **Step 5: Commit.** `git commit -am "feat(core): mean±std aggregation; seed-stable breakdown bins"`

### Task 4: Run command: splits, seeds, per-seed folders, skip missing data

**Files:**
- Modify: `radar/core/paths.py`, `radar/core/run.py`, `.gitignore` (keep `results/**/raw/`)
- Test: `tests/test_core.py` (update the run tests)

**Interfaces:**
- Consumes: `mean_std` (Task 3), `load(..., split)` (Task 2), `device()` (Task 1).
- Produces:
  - `paths.results_dir(data, source, split="standard") -> root/results/data/source/split`
  - `paths.models_dir(data, source, split="standard", seed=0) -> root/models/data/source/split/seed{seed}`
  - `paths.run_hint(data, source, split="standard")` includes `--split {split}`
  - `run_one(data, source, split, seeds: list[int], models, quick, ff_direct=True, ablation=True) -> None`
  - Per seed `k`, it writes `results_dir/seed{k}/{summary,robustness,breakdown}.csv` and `results_dir/seed{k}/raw/metrics.json` (the existing per-seed content).
  - Split level:
    - `summary.csv`: keys `model`; each metric column plus `<metric>_std`
    - `robustness.csv`: keys `model, level`
    - `breakdown.csv`: keys `model, key, bin_lo, bin_hi`
    - `metrics.json`: the committed file, specified below
  - `metrics.json` holds:
    - `class_names`, `foe_classes`, `perturbation`, `added_noise`, `source_note`, `foe_note`
    - `seeds`, `quick`, `device`, `git_commit` (from `git rev-parse HEAD`, or `"unknown"`)
    - `versions`: torch, sklearn, xgboost, numpy
    - `wall_seconds`
    - `cm` and `ff_cm` per model from the first seed
    - `report` per model from the first seed
  - CLI: `--data {sar,signal,all}`, `--source {name|all}`, `--split {name|all}`, `--seeds INT…` (default `[0]`), `--quick`, `--no-ff-direct`, `--no-ablation`, `--final`.
    - `all` expands from `dt.splits`.
    - A `FileNotFoundError` from `load` prints `SKIP <data>/<source>/<split>: <msg>` and continues.
    - `main` raises `SystemExit(1)` if no combination ran.
  - The ff-direct and ablation flags are accepted but no-ops until Tasks 10–11.

- [ ] **Step 1: Update and add tests**

```python
def test_quick_run_writes_everything(quick_root):          # replaces the old one
    for d in DATA_TYPES:
        r = quick_root / "results" / d / "synthetic" / "standard"
        s = pd.read_csv(r / "summary.csv")
        assert s.model.tolist() == ["svm", "rf", "xgb", "cnn"] and "accuracy_std" in s
        assert (r / "seed0" / "summary.csv").exists() and (r / "seed1" / "summary.csv").exists()
        info = json.loads((r / "metrics.json").read_text())
        assert info["seeds"] == [0, 1] and set(info["cm"]) == {"svm", "rf", "xgb", "cnn"}
        assert (quick_root / "models" / d / "synthetic" / "standard" / "seed0" / "cnn.pt").exists()

def test_missing_data_is_skipped_not_fatal(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path)); monkeypatch.setenv("RADAR_DATA", str(tmp_path / "nodata"))
    run.main(["--data", "sar", "--source", "all", "--models", "svm", "--quick"])  # synthetic runs; real sources skip
    assert (tmp_path / "results" / "sar" / "synthetic" / "standard" / "metrics.json").exists()
    # from Task 6 on, also: assert "SKIP sar/mstar_kaggle/standard" in capsys.readouterr().out

def test_nothing_ran_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(tmp_path)); monkeypatch.setenv("RADAR_DATA", str(tmp_path / "nodata"))
    with pytest.raises(SystemExit):
        run.main(["--data", "sar", "--source", "mstar_kaggle", "--quick"])
```

  - Change the `quick_root` fixture to `run.main(["--data", "all", "--source", "all", "--split", "all", "--seeds", "0", "1", "--quick"])`. Set `RADAR_DATA` to the fixture trees from Task 6/7 once they exist.
  - Until then, `mstar_kaggle` doesn't exist yet. Add the last test in Task 6.
  - Update `test_model_subset_writes_only_those` and `test_quick_run_never_touches_repo_results` to the new paths.

- [ ] **Step 2: Run them.** Expected: FAIL on the paths.
- [ ] **Step 3: Implement the layout, the CLI expansion, the skip logic and the split-level aggregation** (by calling `mean_std`). Save models per seed.
- [ ] **Step 4: Run the full suite.** The app tests will fail until Task 5. Mark them `xfail(reason="Task 5")` in this commit only if Task 5 isn't done in the same sitting. Prefer doing Task 5 right away.
- [ ] **Step 5: Commit.** `git commit -am "feat(core): per-split, per-seed results with mean±std and metrics.json; skip missing data"`

### Task 5: App on the new layout (minimal) and retiring the old results

**Files:**
- Modify: `app/common.py`, `app/pages/*.py`
- Delete: `results/sar/synthetic/*.csv`, `results/signal/synthetic/*.csv` (old layout; regenerated in Task 15)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces:
  - `common.pick() -> (data, dt, source, split)`. It lists only sources and splits whose folder contains `metrics.json`. With none, it falls back to `("synthetic", "standard")` and shows the hint.
  - `common.run_info(data, source, split) -> dict`: reads the split-level `metrics.json`.
  - `common.bundle(data, source, split, seed)`: cached. A `FileNotFoundError` returns `None`.
  - `common.models(data, source, split, seed, n_classes)`: models from `models_dir(..., seed=info["seeds"][0])`.

- [ ] **Step 1: Write the failing test**

```python
def test_pick_ignores_dirs_without_metrics(quick_root, tmp_path, monkeypatch):
    root = tmp_path / "root"; shutil.copytree(quick_root, root)
    (root / "results" / "sar" / "stale").mkdir()              # old-layout folder: no metrics.json anywhere
    (root / "results" / "sar" / "stale" / "summary.csv").write_text("model\nsvm\n")
    monkeypatch.setenv("RADAR_ROOT", str(root))
    at = AppTest.from_file(str(APP / "pages" / "2_Compare_Models.py"), default_timeout=120).run()
    assert not at.exception and "stale" not in at.sidebar.selectbox(key="source_sar").options
```

  Update the existing app tests so they no longer depend on the old paths.

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Add the split selectbox (`key=f"split_{data}_{source}"`).
  - Pages read `info` from the split level.
  - Compare shows `accuracy` and `accuracy_std` side by side. The fancy formatting comes in Task 14.
  - Predict uses seed `info["seeds"][0]`.
- [ ] **Step 4: Run the full suite.** Expected: all pass.
- [ ] **Step 5: Commit.** `git rm` the old CSVs, then `git commit -am "feat(app): read per-split results; drop old-layout results (regenerated by --final)"`

---

## Phase 2: Real SAR

### Task 6: Kaggle MSTAR source (`mstar_kaggle`)

**Files:**
- Create: `radar/sar/real.py`, `tests/fixtures_data.py`
- Modify: `radar/sar/__init__.py`, `tests/test_contract_sar.py`, `docs/decisions.md`, `README.md`

**Interfaces:**
- Produces:
  - `KAGGLE_CLASSES = ["2S1", "BRDM_2", "BTR_60", "D7", "T62", "ZIL131", "ZSU_23_4"]`
  - `KAGGLE_FOE = frozenset({"T62", "ZSU_23_4", "2S1"})`
  - `load_kaggle(root: Path) -> tuple[np.ndarray, np.ndarray, int]`: returns `X` (N, 64, 64) float32 in [0, 1], `y` int64 indexing `KAGGLE_CLASSES`, and the number of skipped files.
    - Skip names containing `copy`, case-insensitive.
    - Skip the `SLICY` folder.
    - Deduplicate by MD5.
    - Skip undecodable files with `warnings.warn`.
    - Grayscale from channel 0. Crop the centre 50%: `[92:276, 92:276]` on 368 px, computed as `s//4 : s - s//4`. Resize to 64 with anti-aliasing, then divide by 255.
    - Cache the result at `root/.argus_cache.npz`, keyed by a hash of the sorted file list.
  - `tests/fixtures_data.py`: `make_kaggle_tree(root: Path, n_per_class: int = 8) -> Path`. It writes random 368×368 RGB JPEGs for the 7 classes plus `SLICY`, one `X (copy).JPG` duplicate per class, and one corrupt `bad.JPG` (bytes `b"not a jpeg"`). It returns the `Padded_imgs` folder's parent.
  - `SarData.splits["mstar_kaggle"] = ["standard"]`: a stratified 75/25 split with `train_test_split(..., stratify=y, random_state=seed)`. `X_test_clean=None`, `meta_test={}`.

- [ ] **Step 1: Write the failing tests** (in `test_contract_sar.py`)

```python
from tests.fixtures_data import make_kaggle_tree

def test_kaggle_dedup_and_slicy_dropped(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path)); make_kaggle_tree(tmp_path / "mstar_kaggle8")
    b = SarData().load("mstar_kaggle", seed=0)
    assert b.class_names == KAGGLE_CLASSES and "SLICY" not in b.class_names and b.foe_classes == KAGGLE_FOE
    assert len(b.y_train) + len(b.y_test) == 7 * 8            # copies and corrupt file excluded
    assert b.X_train.shape[1:] == (64, 64) and b.X_train.dtype == np.float32 and 0 <= b.X_train.min() and b.X_train.max() <= 1
    assert b.X_test_clean is None

def test_kaggle_skips_corrupt_file(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path)); make_kaggle_tree(tmp_path / "mstar_kaggle8")
    with pytest.warns(UserWarning):
        b = SarData().load("mstar_kaggle", seed=0)
    assert "skipped 1" in b.source_note

def test_kaggle_train_test_disjoint(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path)); make_kaggle_tree(tmp_path / "mstar_kaggle8")
    b = SarData().load("mstar_kaggle", seed=0)
    tr = {x.tobytes() for x in b.X_train}
    assert not any(x.tobytes() in tr for x in b.X_test)

def test_kaggle_missing_data_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="mstar_kaggle8"):
        SarData().load("mstar_kaggle", seed=0)
```

  - Also add `test_nothing_ran_exits_nonzero` from Task 4.
  - Make `tests/` importable: add an empty `tests/__init__.py`, or use a `conftest.py` path insert.

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement `load_kaggle` and the source branch in `SarData.load`.** The `FileNotFoundError` message must contain the path and "download https://www.kaggle.com/datasets/atreyamajumdar/mstar-dataset-8-classes and unzip into data/mstar_kaggle8/".
- [ ] **Step 4: Check on the real data.** Run `.venv/Scripts/python -c "from radar.sar import SarData; b=SarData().load('mstar_kaggle'); print(len(b.y_train), len(b.y_test), b.source_note)"`. Expected: 6149 in total. Save one crop per class with `render` to the scratchpad and look at it. The target must sit inside the crop; adjust the crop fraction if not, and record it.
- [ ] **Step 5: Run the full suite.**
- [ ] **Step 6: Document.**
  - **D13 (real SAR sources), part 1:** Kaggle; the 2,047 byte-exact `(copy)` files dropped; SLICY dropped (a non-vehicle calibration target with an image-quality shortcut); the crop and resize; the 75/25 stratified split; no angles; the Friend/Foe grouping follows D6 and is arbitrary.
  - **README "Data" section:** the Kaggle download and the folder.
- [ ] **Step 7: Commit.** `git commit -am "feat(sar): Kaggle MSTAR source, deduplicated, SLICY dropped (D13)"`

### Task 7: SAMPLE source and the synthetic `aspect_holdout`

**Files:**
- Modify: `radar/sar/real.py`, `radar/sar/__init__.py`, `tests/fixtures_data.py`, `tests/test_contract_sar.py`, `docs/decisions.md`, `README.md`

**Interfaces:**
- Produces:
  - `SAMPLE_CLASSES = ["2S1", "BMP2", "BTR70", "M1", "M2", "M35", "M548", "M60", "T72", "ZSU23"]`. The folder names are lowercase, so map them with `.upper()`; `zsu23` becomes `ZSU23`.
  - `SAMPLE_FOE = frozenset({"2S1", "BMP2", "T72", "ZSU23"})`.
  - `load_sample(root: Path) -> tuple[X, y, meta: dict[str, np.ndarray]]`. It reads `png_images/qpm/{real,synth}/<cls>/*.png` and resizes 128 → 64 into [0, 1]. Metadata comes from a regex on the filename: `_(real|synth)_.*elevDeg_(\d+)_azCenter_(\d+)`, giving `aspect_deg`, `depression_deg` and `synthetic` (0 or 1).
  - `SarData.splits`:
    - `{"synthetic": ["standard", "aspect_holdout"], "mstar_kaggle": ["standard"], "sample": ["standard", "sim2real", "aspect_holdout"]}`
  - SAMPLE splits:
    - `standard`: real chips; train at `depression == 17`, test at `< 17`
    - `sim2real`: train on synthetic, test on real
    - `aspect_holdout`: real chips; train at `aspect < 45`, test at `≥ 45`
  - Every SAMPLE split fills `meta_train` and `meta_test` (aspect, depression, synthetic) and sets `X_test_clean=None`.
  - Synthetic `aspect_holdout`: `_split(per_class, rng, aspect_range=(lo, hi))`. Train at `(0, 180)`, test at `(180, 360)`. The clean copies are kept.
  - `_check_split(y_train, y_test, n_classes, source, split)`: raises `ValueError(f"{source}/{split}: class {name} has no {train|test} samples")`.
  - `make_sample_tree(root, n_per_class=6)`: writes 128×128 PNGs named `<cls>_<real|synth>_A_elevDeg_<15|16|17>_azCenter_<010..079>_22_serial_x.png`, with both depressions and both aspect halves represented for every class.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("split", ["standard", "sim2real", "aspect_holdout"])
def test_sample_split_protocols(tmp_path, monkeypatch, split):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path)); make_sample_tree(tmp_path / "sample")
    b = SarData().load("sample", seed=0, split=split)
    mt, ms = b.meta_train, b.meta_test
    if split == "standard":
        assert (mt["depression_deg"] == 17).all() and (ms["depression_deg"] < 17).all()
        assert (mt["synthetic"] == 0).all() and (ms["synthetic"] == 0).all()
    if split == "sim2real":
        assert (mt["synthetic"] == 1).all() and (ms["synthetic"] == 0).all()
    if split == "aspect_holdout":
        assert (mt["aspect_deg"] < 45).all() and (ms["aspect_deg"] >= 45).all()
    assert b.class_names == SAMPLE_CLASSES and b.X_test_clean is None

def test_synthetic_aspect_holdout_ranges():
    b = SarData().load("synthetic", seed=0, split="aspect_holdout")
    assert (b.meta_test["aspect_deg"] >= 180).all() and (b.meta_train["aspect_deg"] < 180).all()
    assert b.X_test_clean is not None

def test_split_missing_class_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_DATA", str(tmp_path)); root = make_sample_tree(tmp_path / "sample")
    for f in (root / "png_images" / "qpm" / "real" / "m1").glob("*elevDeg_017*"): f.unlink()
    with pytest.raises(ValueError, match="M1"):
        SarData().load("sample", seed=0, split="standard")
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** The `FileNotFoundError` message must say: "git clone https://github.com/benjaminlewis-afrl/SAMPLE_dataset_public data/sample, then delete data/sample/.git and data/sample/mat_files".
- [ ] **Step 4: Check on the real data.** Print the train and test counts for each split. Expected:
  - standard: 539 train / 806 test
  - sim2real: 1345 / 1345
  - aspect_holdout: counts that add up to 1345
- [ ] **Step 5: Run the full suite** (the `quick_root` fixture now sets `RADAR_DATA` to fixture trees containing both datasets, so every source and split gets smoke-tested).
- [ ] **Step 6: Document.**
  - **D13, part 2:** SAMPLE; the three protocols and why; the Friend/Foe grouping follows D6, with the US vehicles friend; the clone-and-trim command.
  - **D12** (contract v2 and splits), if Task 2 didn't add it.
  - **README:** the SAMPLE steps.
- [ ] **Step 7: Commit.** `git commit -am "feat(sar): SAMPLE source with depression, sim2real and aspect-holdout protocols; synthetic aspect holdout (D12, D13)"`

---

## Phase 3: Signal realism

### Task 8: T1–T4 time-frequency codes

**Files:**
- Modify: `radar/signal/waveforms.py`, `tests/test_contract_signal.py`

**Interfaces:**
- Produces:
  - `CLASS_NAMES = ["LFM", "Costas", "Barker", "Frank", "P1", "P2", "P3", "P4", "T1", "T2", "T3", "T4"]`
  - `FOE = frozenset({"Costas", "Frank", "P3", "P4", "T1", "T3"})`
  - `t_code_phase(cls: str, L: int, k: int, n: int, rng) -> np.ndarray`, with `t = np.arange(L)`, `T = L`, `j = floor(k t / T)`:
    - T1: `mod(2π/n · floor((k t − j T) · j n / T), 2π)`
    - T2: `mod(2π/n · floor((k t − j T) · (2j − k + 1)/T · n/2), 2π)`
    - T3: `mod(2π/n · floor(n Δf t² / (2 T)), 2π)`, with `Δf ∈ U(0.05, 0.3)`
    - T4: `mod(2π/n · floor(n Δf t² / (2 T) − n Δf t / 2), 2π)`
  - In `_pulse`: `L ∈ [256, 896]`, `k ∈ {4, 5, 6}`, `n ∈ {2, 3, 4, 5, 6}`.

- [ ] **Step 1: Update and add tests.**
  - `test_classes_and_foe` uses the new lists.
  - The unit-power, shape and determinism test already loops over `CLASS_NAMES`, so it covers T1–T4.
  - Add:

```python
def test_t_codes_differ_and_are_phase_quantised():
    from radar.signal.waveforms import t_code_phase
    ph = {c: t_code_phase(c, 512, 4, 4, np.random.default_rng(0)) for c in ["T1", "T2", "T3", "T4"]}
    assert all(not np.allclose(ph[a], ph[b]) for a in ph for b in ph if a < b)
    for p in ph.values():
        assert np.allclose(np.mod(p * 4 / (2 * np.pi), 1), 0, atol=1e-9)   # multiples of 2π/n
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.**
- [ ] **Step 5: Commit.** `git commit -am "feat(signal): T1–T4 time-frequency codes (12 classes)"`

### Task 9: Receiver impairments and `snr_holdout`

**Files:**
- Create: `radar/signal/impairments.py`
- Modify: `radar/signal/waveforms.py` (call `impair` before normalising to unit power), `radar/signal/__init__.py`, `tests/test_contract_signal.py`, `docs/decisions.md`

**Interfaces:**
- Produces:
  - `impair(x: np.ndarray, rng) -> np.ndarray`: complex in, same length out. Applied in order:
    1. phase noise: a random walk with per-sample σ ∈ U(0, 0.01) rad
    2. multipath: 2–3 taps at delays 1–10 samples, |g| ∈ U(0.1, 0.4), uniform phase
    3. IQ imbalance: gain ε ∈ U(0, 0.1), phase ∈ U(0, 5°)
    4. DC offset: |d| ∈ U(0, 0.05)
  - `SignalData.splits = {"synthetic": ["standard", "snr_holdout"]}`. `snr_holdout`: train SNR ∈ U(5, 20), test ∈ U(−10, 20). The clean copies (impairments, no AWGN) are kept.
  - `source_note` cites the "DeepRadar protocol (arXiv 2305.03192)" and says the signals are generated.

- [ ] **Step 1: Write the failing tests**

```python
def test_impairments_change_signal_keep_power_and_finite():
    from radar.signal.impairments import impair
    x = generate("LFM", np.random.default_rng(0))
    y = impair(x.astype(np.complex128), np.random.default_rng(1))
    assert y.shape == x.shape and np.isfinite(y).all() and not np.allclose(x, y)

def test_snr_holdout_train_range():
    b = SignalData().load("synthetic", seed=0, split="snr_holdout")
    assert (b.meta_train["snr_db"] >= 5).all() and b.meta_test["snr_db"].min() < 0
```

  The existing tests (unit power, AWGN hits the requested SNR, features finite at −10 dB) must still pass.

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Sanity-check the accuracy.** Run `run --data signal --models rf cnn --seeds 0`, not quick; it writes to the real results, which get overwritten by Task 15. Expected: RF ≥ 0.6 and CNN ≥ 0.7 overall. If the T-codes collapse into P-codes, check per-class recall in `seed0/raw/metrics.json`. Record the numbers in the commit message.
- [ ] **Step 5: Run the full suite.**
- [ ] **Step 6: Document D14 (signal realism):** the DeepRadar protocol, T1–T4, the impairment list and magnitudes, that clean means "impaired, no AWGN", `snr_holdout`, and the new foe classes T1 and T3 (an arbitrary grouping).
- [ ] **Step 7: Commit.** `git commit -am "feat(signal): receiver impairments, snr_holdout protocol (D14)"`

---

## Phase 4–5: Direct Friend/Foe and ablations

### Task 10: Direct Friend/Foe classifier

**Files:**
- Create: `radar/core/ffdirect.py`
- Modify: `radar/core/run.py`, `radar/core/models.py`
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `train_models`, `make_predictor`, `friend_foe`.
- Produces:
  - `ff_direct(dt, bundle, names, seed, cnn_epochs) -> tuple[dict, list[dict]]`: returns the fitted binary models and rows `{model, mode: "direct", ff_accuracy, ff_precision, ff_recall, ff_f1}`.
    - The label is `friend_foe(y, ...)` as int64.
    - The CNN uses `build_cnn(2)`.
    - It reuses `train_models` with a `replace(bundle, y_train=…, class_names=["Friend", "Foe"], foe_classes=frozenset({"Foe"}))`.
  - `run_one` (standard split only, unless `--no-ff-direct`):
    - per seed, it writes the derived rows from `metrics` plus the direct rows to `seed{k}/ff_direct.csv`
    - at split level, `ff_direct.csv` holds `mean_std` over `model, mode`
    - the models are saved as `ff_<name>.joblib` and `ff_cnn.pt` in the seed folder
  - `load_ff_models(dt, d: Path) -> dict` loads them.

- [ ] **Step 1: Write the failing test**

```python
def test_ff_direct_rows_and_models(quick_root):
    r = quick_root / "results" / "sar" / "synthetic" / "standard"
    f = pd.read_csv(r / "ff_direct.csv")
    assert set(f["mode"]) == {"derived", "direct"} and set(f.model) == {"svm", "rf", "xgb", "cnn"}
    assert f.ff_accuracy.between(0, 1).all() and "ff_accuracy_std" in f
    from radar.core.models import load_ff_models
    assert set(load_ff_models(DATA_TYPES["sar"], quick_root / "models" / "sar" / "synthetic" / "standard" / "seed0")) == {"svm", "rf", "xgb", "cnn"}
    assert not (quick_root / "results" / "sar" / "synthetic" / "aspect_holdout" / "ff_direct.csv").exists()
```

- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.**
- [ ] **Step 5: Commit.** `git commit -am "feat(core): direct Friend/Foe classifiers vs derived"`

### Task 11: Feature-group ablations

**Files:**
- Create: `radar/core/ablation.py`
- Modify: `radar/sar/__init__.py`, `radar/signal/__init__.py` (`feature_groups`), `radar/core/run.py`
- Test: `tests/test_core.py`, `tests/test_contract_sar.py`, `tests/test_contract_signal.py`

**Interfaces:**
- Produces:
  - SAR `feature_groups = {"hog": slice(0, 1764), "glcm": slice(1764, 1772), "stats": slice(1772, 1778)}`
  - Signal `feature_groups = {"global": slice(0, 17), "if_track": slice(17, 33), "phase_hist": slice(33, 49)}`
  - `ablation(dt, bundle, seed) -> list[dict]`: rows `{feature_set, model, accuracy, macro_f1}`.
    - `feature_set` ∈ `"all"`, `"only:<g>"`, `"minus:<g>"`.
    - Models are `build_classical(seed)` for svm, rf and xgb.
    - Features are computed once and sliced.
  - `run_one` (standard split only, unless `--no-ablation`) writes `seed{k}/ablation.csv`, and at split level `ablation.csv` aggregated over `feature_set, model`.

- [ ] **Step 1: Write the failing tests**

```python
def test_feature_groups_tile_features(dtb):        # test_core.py
    dt, b = dtb
    F = dt.features(b.X_test[:2]); cols = np.zeros(F.shape[1], int)
    for s in dt.feature_groups.values(): cols[s] += 1
    assert (cols == 1).all()

def test_ablation_written(quick_root):
    a = pd.read_csv(quick_root / "results" / "signal" / "synthetic" / "standard" / "ablation.csv")
    assert {"all", "only:if_track", "minus:phase_hist"} <= set(a.feature_set) and set(a.model) == {"svm", "rf", "xgb"}
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.**
- [ ] **Step 5: Commit.** `git commit -am "feat(core): feature-group ablations for classical models"`

---

## Phase 6: Figures and report

### Task 12: `radar/core/figures.py` and `radar/core/report.py`

**Files:**
- Create: `radar/core/figures.py`, `radar/core/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Produces, in `figures.py` (each function returns a `matplotlib.figure.Figure`; none calls `pyplot`; the app reuses them in Task 14):
  - `metric_bars(summary: DataFrame, metric: str)`: bars with `<metric>_std` error bars
  - `confusion(cm: list[list[int]], labels: list[str], title: str)`
  - `robustness_curves(rob: DataFrame, metric: str, x_label: str)`: lines with ±std bands
  - `breakdown_bars(bd: DataFrame, key: str)`
  - `protocol_compare(summaries: dict[str, DataFrame], metric="accuracy")`: grouped bars by split
  - `ff_compare(ff: DataFrame)`: derived vs direct
  - `ablation_bars(ab: DataFrame)`
  - `sample_grid(dt, bundle)`: one test sample per class, drawn with `dt.render`, assembled into a grid
- Produces, in `report.py`:
  - `main(argv=None)`: walks `results/<data>/<source>/<split>/` folders that contain `metrics.json`.
  - It writes `results/figures/<data>_<source>_<split>_<kind>.{png,pdf}` at 150 dpi.
  - It writes `results/REPORT.md` with these sections:
    - title and how to reproduce (`python -m radar.core.run --final`)
    - per data type → source: `source_note`, `foe_note`, the protocol table (accuracy mean ± std per model per split), the summary table formatted `0.912 ± 0.010`, the figure links, ff-direct and ablation tables
    - a "Limitations" section with the four fixed bullets from spec §5.8
  - The sample grid loads the bundle read-only. A missing `data/` folder skips the grid and notes it.

- [ ] **Step 1: Write the failing test**

```python
def test_report_from_quick_root(quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root))
    from radar.core import report
    report.main([])
    rep = (quick_root / "results" / "REPORT.md").read_text()
    assert "±" in rep and "Limitations" in rep and "arbitrary" in rep.lower() and "--final" in rep
    figs = list((quick_root / "results" / "figures").glob("*.png"))
    assert any("robustness" in f.name for f in figs) and any("confusion" in f.name for f in figs)
    assert all(f.with_suffix(".pdf").exists() for f in figs)
```

- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.** Open two of the PNGs to check their readability.
- [ ] **Step 5: Commit.** `git commit -am "feat(core): paper figures and REPORT.md generated from results"`

### Task 13: `--final` preset, then start the full run (phase 6b)

**Files:**
- Modify: `radar/core/run.py`, `README.md`
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `--final` ≡ `--data all --source all --split all --seeds 0 1 2`, with ff-direct and ablation on, followed by `report.main([])`. It's mutually exclusive with `--quick`.

- [ ] **Step 1: Write the failing test** (it only checks the argument expansion, without running)

```python
def test_final_expands_to_full_matrix(monkeypatch):
    calls = []
    monkeypatch.setattr(run, "run_one", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr("radar.core.report.main", lambda argv=None: None)
    run.main(["--final"])
    combos = {(a[0], a[1], a[2]) for a, _ in calls}
    assert ("sar", "sample", "sim2real") in combos and ("signal", "synthetic", "snr_holdout") in combos
    assert all(a[3] == [0, 1, 2] for a, _ in calls)
```

  Check the existence of data before calling `run_one`, so the test sees every combination. The test machine has `data/`; if it doesn't, the test must monkeypatch `RADAR_DATA` to fixture trees.

- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement.** Add `python -m radar.core.run --final` to the README as "reproduce every number".
- [ ] **Step 4: Run the full suite and commit.** `git commit -am "feat(core): --final preset reproduces every reported number"`
- [ ] **Step 5: Start the run in the background.** `.venv/Scripts/python -m radar.core.run --final > final_run.log 2>&1` (`final_run.log` is gitignored via `*.log`). Note the start time. Continue with Task 14 while it runs. If a later task changes data or models, re-run only the affected `--data/--source/--split`.

---

## Phase 7: App (functional)

### Task 14: All pages expose all results

**Files:**
- Modify: `app/app.py`, `app/common.py`, `app/pages/1_Predict.py`, `app/pages/2_Compare_Models.py`, `app/pages/3_Robustness.py`
- Test: `tests/test_core.py` (app section)

**Interfaces:**
- Consumes: `figures.*` (Task 12), `load_ff_models` (Task 10), `common.pick/run_info/bundle/models` (Task 5).
- Produces:
  - **Home (`app.py`):** the overview, then one dataset card per data type × source that has results. A card shows the class count, the train/test counts from the seed0 report support, the protocols available, `source_note`, `foe_note`, and the `sample_grid` PNG from `results/figures` if present.
  - **Predict:**
    - the existing modes
    - a table: model, predicted, confidence, derived Friend/Foe, direct Friend/Foe (when ff models exist, else "—"), true label, true Friend/Foe
    - a top-3 probability bar chart per model
    - if `bundle` is `None`: "This source's data isn't on this machine: <download step>" and stop
  - **Compare:**
    - the table formatted `mean ± std`
    - `metric_bars` and `confusion`
    - `ff_compare` with its table (when `ff_direct.csv` exists)
    - `ablation_bars` with its table (when `ablation.csv` exists)
  - **Robustness:**
    - `robustness_curves` with the "(added noise)" label when `added_noise`
    - `breakdown_bars`
    - `protocol_compare` across the source's splits that have results

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
@pytest.mark.parametrize("combo", [("sar", "sample", "sim2real"), ("sar", "mstar_kaggle", "standard"), ("signal", "synthetic", "snr_holdout")])
def test_pages_render_every_source_split(page, combo, quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root)); monkeypatch.setenv("RADAR_DATA", str(quick_root / "data"))
    at = AppTest.from_file(str(page), default_timeout=180).run()
    d, s, sp = combo
    at.sidebar.selectbox(key="data").set_value(d).run()
    at.sidebar.selectbox(key=f"source_{d}").set_value(s).run()
    at.sidebar.selectbox(key=f"split_{d}_{s}").set_value(sp).run()
    assert not at.exception

def test_pages_render_without_data(quick_root, tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root)); monkeypatch.setenv("RADAR_DATA", str(tmp_path / "none"))
    for page in PAGES[2:]:   # Compare, Robustness render from committed files
        assert not AppTest.from_file(str(page), default_timeout=180).run().exception
    at = AppTest.from_file(str(APP / "pages" / "1_Predict.py"), default_timeout=180).run()
    at.sidebar.selectbox(key="source_sar").set_value("sample").run()
    assert not at.exception and any("data" in e.value.lower() for e in at.error + at.warning)

def test_predict_shows_direct_ff_column(quick_root, monkeypatch):
    monkeypatch.setenv("RADAR_ROOT", str(quick_root))
    at = AppTest.from_file(str(APP / "pages" / "1_Predict.py"), default_timeout=180).run()
    assert "direct friend/foe" in at.dataframe[0].value.columns
```

  - The `quick_root` fixture copies the fixture data trees under `quick_root / "data"`.
  - The existing app tests stay.

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Keep the styling plain; Task 16 does the polish.
- [ ] **Step 4: Run the full suite.** Then look at it with the real results (if the final run has produced some): `preview_start {name: "argus-demo"}`, click through every page and source, and check the console for errors.
- [ ] **Step 5: Commit.** `git commit -am "feat(app): dataset cards, mean±std, direct FF, ablations, protocol comparison"`

---

## Phase 8: Final results and docs

### Task 15: Commit the final results, check them for sanity, finish the docs

**Files:**
- Commit: `results/**` (CSVs, split-level `metrics.json`, `figures/`, `REPORT.md`); per-seed `raw/` stays ignored
- Modify: `README.md`, `docs/decisions.md` (D16 plus implementer calls), `docs/brief.md`

- [ ] **Step 1: Check the final run.** Confirm `final_run.log` ended without a traceback, and that every expected `metrics.json` exists. The count should be 2 + 1 + 3 = 6 SAR folders and 2 signal folders.
- [ ] **Step 2: Sanity-check the numbers** (write each finding into REPORT's Limitations section or into decisions):
  - [ ] Any accuracy ≥ 0.99 on a real source means checking for leakage. Re-run the disjointness check on the real data.
  - [ ] `sample/sim2real` should be below `sample/standard`. If it's higher, investigate.
  - [ ] The `*_holdout` splits should be at or below `standard` for the same source.
  - [ ] The CNN train time is consistent with the device in `metrics.json`.
  - [ ] The per-class recall for T1–T4 isn't all zero.
- [ ] **Step 3: Regenerate the report** if any rerun happened: `python -m radar.core.report`.
- [ ] **Step 4: Document.**
  - **D16 (multi-seed outputs and layout):** seeds 0 1 2, `mean_std` with ddof 0, the folder layout, the committed vs ignored files, and the app using the seed-0 models.
  - **Implementer calls** for every builder call in the spec: the crop fraction, the cache file, the ablation scope, the merging of `run.json` into `metrics.json`, the bin rule.
  - **`docs/brief.md`:** a "Status at final evaluation" section that links `results/REPORT.md`.
  - **README:** a final pass covering setup, GPU, data, `--final`, the report and the app.
- [ ] **Step 5: Run the full suite and commit.** `git add results docs README.md && git commit -m "results: final 3-seed runs, figures and report (D16)"`

---

## Phase 9: Polish

### Task 16: UI polish with impeccable

**Files:**
- Modify: `app/**`; optionally `.streamlit/config.toml` (theme) and `radar/core/figures.py` (chart style; the figures are shared with the report)

- [ ] **Step 1: Invoke the `impeccable:impeccable` skill.**
  - Brief: "Polish the Streamlit demo of a radar target classification project for an academic final evaluation. It must look finished and credible. Don't change behaviour, page names, widget keys or data flow. All `tests/test_core.py` app tests must stay green."
  - Follow its workflow.
- [ ] **Step 2: Constraints the polish must keep:**
  - every widget `key` used by the tests
  - the three page filenames
  - the Friend/Foe disclaimer on every page
  - no training in the app
- [ ] **Step 3: Run the full suite.** Then use `preview_start argus-demo`, check every page with screenshots, and confirm the console is clean.
- [ ] **Step 4: If the figure style changed,** run `python -m radar.core.report` again and commit the new figures.
- [ ] **Step 5: Commit.** `git commit -am "style(app): final UI polish"`

---

## Phase 10: Verification and merge

### Task 17: Clean-clone check, rehearsal, merge

**Files:**
- Create: `docs/demo-script.md` (a 5-minute walkthrough: Home cards → Predict on a SAMPLE chip at high speckle → Compare (ff-direct, ablation) → Robustness (protocol comparison), with the talking point for each)

- [ ] **Step 1: Clean-clone check.**
  - Run `git clone -b core/final . <scratchpad>/argus-clean`.
  - Create a venv there, install `-r requirements.txt`, and run `pytest -q`. Expected: all pass, with the real-data tests skipped.
  - Run Streamlit in the clone. Expected: Home, Compare and Robustness render from the committed results, and Predict shows the run command.
- [ ] **Step 2: Full app check on this machine** (data and models present): every page × every source and split, via preview, without errors.
- [ ] **Step 3: Write `docs/demo-script.md`.**
- [ ] **Step 4: Merge.** Ask the user before merging into `main` and pushing (it's outward-facing). Then `git checkout main && git merge --no-ff core/final`. Push only if the user says so.
