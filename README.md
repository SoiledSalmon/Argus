# Argus: Target Classification from Radar Signal Data

AIML Lab semester project (RVCE). The project classifies synthetic SAR chips and radar waveforms by object type and by Friend/Foe. It compares SVM, Random Forest, XGBoost and a CNN.

Read `docs/brief.md` and `docs/decisions.md` first. Work is split by owner, as set out in `docs/decisions.md` (D2).

## Setup (Python 3.12+; tested on 3.14)

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

`requirements.txt` installs the **CPU** build of PyTorch, so everything runs on any laptop.

**Optional GPU (NVIDIA):** after the step above, replace torch with a CUDA build. The development laptop (RTX 3050) uses:

```
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect: 2.14.1+cu130 True
```

The CNNs then train on the GPU automatically. Set `RADAR_DEVICE=cpu` to force the CPU. Models are always saved for the CPU, so the demo app never needs a GPU (decision D15).

## Data (real datasets; gitignored under `data/`)

The synthetic data needs no download. The real SAR sources are skipped, with a message, until their data is in place. Set `RADAR_DATA` to keep the data elsewhere.

- **Kaggle MSTAR (`--source mstar_kaggle`):** download <https://www.kaggle.com/datasets/atreyamajumdar/mstar-dataset-8-classes> (free Kaggle login) and unzip it into `data/mstar_kaggle8/`, so that `data/mstar_kaggle8/Padded_imgs/2S1/` exists. The loader drops the duplicate `(copy)` files and the SLICY class itself (decision D13). Its first load takes about 1.5 min; after that it's cached.
- **SAMPLE (`--source sample`; protocols `standard`, `sim2real` and `aspect_holdout`):**

  ```
  git clone https://github.com/benjaminlewis-afrl/SAMPLE_dataset_public data/sample
  ```

  Then delete `data/sample/.git` and `data/sample/mat_files/`. This takes the clone from 3 GB down to 83 MB; only `png_images/` is used.

## Commands (run from the repo root)

```
pytest                                   # contract and platform tests
python -m radar.core.run --final         # reproduce EVERY reported number: all data, sources, protocols,
                                         # seeds 0 1 2, then figures + results/REPORT.md
python -m radar.core.run --data sar --source sample --split sim2real --seeds 0 1 2   # one experiment
python -m radar.core.run --data all --quick   # smoke test (writes to a temp folder)
python -m radar.core.report              # regenerate figures and REPORT.md from saved results
streamlit run app/app.py                 # load-only demo
```
