# Argus: Target Classification from Radar Signal Data

An AIML Lab semester project at RV College of Engineering. Argus classifies radar targets by **object type** and by **Friend/Foe** from two kinds of input:

- **SAR image chips:**
  - synthetic MSTAR-style chips
  - Kaggle MSTAR (real)
  - SAMPLE (real, plus its simulated twin)
- **Raw radar waveforms:** 12 synthetic modulation classes with receiver impairments

It compares classical ML on handcrafted features (SVM, Random Forest, XGBoost) with CNNs. It runs them on several evaluation protocols (unseen aspect angles, simulated→real, unseen SNRs), under added noise, over 3 seeds. One command reproduces every number, and a Streamlit app demos the saved models.

> **Friend/Foe is a grouping of object-type classes that we define** (decision D6). It is not independent ground truth, and the app and report say so everywhere.

**Team:** Ananth G Karanth, Anurag G Kharvi, Manoj Gupta D B · **License:** [MIT](LICENSE) · **Status:** complete for the final evaluation (2026-12-08); see [docs/HANDOVER.md](docs/HANDOVER.md) to continue the work.

## Results at a glance

Object-type accuracy, mean over seeds 0 1 2. Full tables, ± std, Friend/Foe metrics and all figures are in [results/REPORT.md](results/REPORT.md).

| Data · source | Protocol | SVM | RF | XGBoost | CNN |
|---|---|---|---|---|---|
| SAR · synthetic | standard | 0.726 | 0.864 | 0.836 | **0.948** |
| SAR · synthetic | unseen aspect angles | 0.324 | 0.379 | 0.403 | **0.417** |
| SAR · Kaggle MSTAR (real) | standard (random 75/25) | 0.825 | 0.698 | 0.871 | **0.983** |
| SAR · SAMPLE (real) | standard (train 17°, test 14–16°) | 0.865 | 0.799 | 0.766 | **0.951** |
| SAR · SAMPLE | unseen aspect angles | 0.675 | 0.627 | 0.612 | **0.785** |
| SAR · SAMPLE | train simulated, test real | 0.268 | 0.323 | 0.262 | **0.361** |
| Signal · synthetic | standard | 0.611 | 0.673 | 0.696 | **0.764** |
| Signal · synthetic | unseen SNRs | 0.484 | 0.636 | 0.659 | **0.663** |

The main finding: accuracy on a standard split hides large generalisation gaps. The gaps are biggest from simulated to measured SAR and to unseen aspect angles.

## Quick start

```
python -m venv .venv
.venv\Scripts\activate          # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                            # ~8 min; real-data tests use built-in fixtures, no downloads needed
streamlit run app/app.py          # the demo: Overview, Compare models and Robustness work straight from the repo
```

You need Python 3.12+ (tested on 3.14). `requirements.txt` installs the **CPU** build of PyTorch, so everything runs on any laptop.

**Live prediction** in the app's Predict page needs trained models. `models/` is not in git, so train them once:

```
python -m radar.core.run --data all --source synthetic --split all --seeds 0     # synthetic only, no downloads
```

**Optional GPU (NVIDIA):** after the steps above, replace torch with a CUDA build. The development laptop (RTX 3050) uses:

```
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect: 2.14.1+cu130 True
```

CNNs and XGBoost then use the GPU automatically. Set `RADAR_DEVICE=cpu` to force the CPU. Models are always saved for the CPU, so the app never needs a GPU (D15).

**Windows:** set `PYTHONUTF8=1` before running scripts that write text files. Some outputs contain `±` and `°`.

## Real datasets (optional; gitignored under `data/`)

Synthetic data needs no download. Without the real datasets, real sources are skipped with a message. Set `RADAR_DATA` to keep the data elsewhere.

- **Kaggle MSTAR (`--source mstar_kaggle`):**
  - Download <https://www.kaggle.com/datasets/atreyamajumdar/mstar-dataset-8-classes> (free Kaggle login).
  - Unzip it into `data/mstar_kaggle8/`, so that `data/mstar_kaggle8/Padded_imgs/2S1/` exists.
  - The loader drops the duplicate `(copy)` files and the SLICY calibration target (D13).
  - The first load takes about 1.5 min; after that it's cached.
- **SAMPLE (`--source sample`; protocols `standard`, `sim2real`, `aspect_holdout`):**

  ```
  git clone https://github.com/benjaminlewis-afrl/SAMPLE_dataset_public data/sample
  ```

  Then delete `data/sample/.git` and `data/sample/mat_files/`. This takes it from 3 GB down to 83 MB; only `png_images/` is used.

## Commands (run from the repo root)

```
python -m radar.core.run --final          # reproduce EVERY reported number (~1.5 h on an RTX 3050): all data,
                                          # sources and protocols, seeds 0 1 2, then figures + results/REPORT.md
python -m radar.core.run --data sar --source sample --split sim2real --seeds 0 1 2   # one experiment
python -m radar.core.run --data all --quick   # smoke test (tiny data, 2 CNN epochs, writes to a temp folder)
python -m radar.core.report               # regenerate figures and REPORT.md from saved results (no training)
streamlit run app/app.py                  # load-only demo
pytest                                    # full test suite
```

Run options: `--data {sar,signal,all}`, `--source <name|all>`, `--split <name|all>`, `--seeds 0 1 2`, `--models svm rf xgb cnn`, `--no-ff-direct`, `--no-ablation`.

## Repository layout

```
radar/                 the Python package
  contracts.py         DataType / DataBundle: the contract every data type implements (D3, D12)
  registry.py          name -> DataType; the only way core/ and app/ find data types
  datadir.py           where real datasets live ($RADAR_DATA or data/)
  sar/                 SAR data type: synthetic chips, Kaggle MSTAR and SAMPLE loaders, features, CNN
  signal/              signal data type: waveform generator, impairments, noise, features, CNN
  core/                data-type-agnostic platform: models, training, evaluation, robustness,
                       Friend/Foe, ablations, aggregation, run command, figures, report
app/                   Streamlit demo (load-only): app.py + pages/
tests/                 pytest suite, including tiny on-disk fixtures of the real datasets
results/               committed outputs of `run --final`: tables, metrics.json, figures, REPORT.md
docs/                  brief, decisions, architecture, handover, demo script, design history
.streamlit/            pinned app theme
models/, data/         local only (gitignored): trained models and downloaded datasets
```

## Documentation

| Read this | For |
|---|---|
| [docs/HANDOVER.md](docs/HANDOVER.md) | **Start here to continue the work:** status, known issues, next steps, gotchas |
| [docs/architecture.md](docs/architecture.md) | How the code fits together, and how to add a data source, data type or model |
| [docs/brief.md](docs/brief.md) | What the project is for, its goals and scope, and its status at final evaluation |
| [docs/decisions.md](docs/decisions.md) | Every agreed decision (D1–D16) and implementer call, with reasons |
| [results/REPORT.md](results/REPORT.md) | Every result table and figure, plus limitations |
| [docs/demo-script.md](docs/demo-script.md) | 5-minute demo walkthrough, with answers to likely questions |
| [docs/presenter-guide.pdf](docs/presenter-guide.pdf) | 7-page presenter guide for teammates: results, figures, click-by-click demo, Q&A (source: `presenter-guide.html`) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to set up, branch, test and record decisions |
| [CHANGELOG.md](CHANGELOG.md) | What changed, milestone by milestone |
| [docs/README.md](docs/README.md) | Index of all docs, including the historical design specs and plans |

## Citing

See [CITATION.cff](CITATION.cff). The datasets keep their own licences and citations:
- Kaggle MSTAR mirror of the AFRL/DARPA MSTAR public release
- SAMPLE: Lewis et al., *A SAR dataset for ATR development: the Synthetic and Measured Paired Labeled Experiment (SAMPLE)*, SPIE 2019
- the DeepRadar waveform protocol (arXiv 2305.03192)
