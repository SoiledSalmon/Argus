"""Shared helpers for the load-only demo. The app never trains (rule 4)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so `radar` imports

import streamlit as st  # noqa: E402

from radar.core import paths  # noqa: E402
from radar.core.models import load_ff_models, load_models  # noqa: E402
from radar.registry import DATA_TYPES  # noqa: E402

FF_NOTE = ("Friend/Foe is a documented grouping of object-type classes (see docs/decisions.md D6), "
           "derived from each model's type prediction. It is not independent ground truth.")


def _with_results(data: str) -> dict[str, list[str]]:
    """{source: [split, ...]} that have a split-level metrics.json, in the data type's declared order."""
    dt, base = DATA_TYPES[data], paths.root() / "results" / data
    found = {s: [sp for sp in dt.splits.get(s, []) if (base / s / sp / "metrics.json").exists()] for s in dt.splits}
    return {s: sps for s, sps in found.items() if sps}


def pick():
    """Sidebar: data type, source and split that have results. Returns (data, DataType, source, split)."""
    data = st.sidebar.selectbox("Data type", list(DATA_TYPES), key="data")
    avail = _with_results(data) or {"synthetic": ["standard"]}
    source = st.sidebar.selectbox("Source", list(avail), key=f"source_{data}")
    split = st.sidebar.selectbox("Protocol (split)", avail[source], key=f"split_{data}_{source}")
    return data, DATA_TYPES[data], source, split


def require(path: Path, data: str, source: str, split: str) -> None:
    if not path.exists():
        st.error(paths.run_hint(data, source, split))
        st.stop()


def run_info(data: str, source: str, split: str) -> dict:
    """Split-level metrics.json (committed; needed by every page); stops with the run command if missing."""
    f = paths.results_dir(data, source, split) / "metrics.json"
    require(f, data, source, split)
    return json.loads(f.read_text())


@st.cache_resource
def _bundle(data: str, source: str, split: str, seed: int):
    return DATA_TYPES[data].load(source, seed=seed, split=split)


def bundle(data: str, source: str, split: str, seed: int):
    """The data bundle, or None if this source's data isn't on this machine (message in the exception)."""
    try:
        return _bundle(data, source, split, seed)
    except FileNotFoundError as e:
        st.warning(f"This source's data isn't on this machine, so samples can't be shown. {e}")
        return None


def models(data: str, source: str, split: str, seed: int, n_classes: int) -> dict:
    """Saved models of one seed, reloaded whenever a run changes the folder's files."""
    d = paths.models_dir(data, source, split, seed)
    stamp = tuple(sorted((f.name, f.stat().st_mtime_ns) for f in d.iterdir())) if d.exists() else ()
    return _models(str(d), data, n_classes, stamp)


@st.cache_resource
def _models(models_dir: str, data: str, n_classes: int, stamp: tuple) -> dict:
    return load_models(DATA_TYPES[data], n_classes, Path(models_dir))


def ff_models(data: str, source: str, split: str, seed: int) -> dict:
    """Direct Friend/Foe models of one seed ({} when the run had none, e.g. non-standard splits)."""
    d = paths.models_dir(data, source, split, seed)
    stamp = tuple(sorted((f.name, f.stat().st_mtime_ns) for f in (d / "ff").iterdir())) if (d / "ff").exists() else ()
    return _ff_models(str(d), data, stamp)


@st.cache_resource
def _ff_models(models_dir: str, data: str, stamp: tuple) -> dict:
    return load_ff_models(DATA_TYPES[data], Path(models_dir)) if stamp else {}


def fmt_mean_std(df, keys: list[str]):
    """Columns with a *_std twin become 'mean ± std' strings; the *_std columns are dropped."""
    out = df[keys].copy()
    for col in df.columns:
        if col in keys or col.endswith("_std"):
            continue
        if f"{col}_std" in df:
            out[col] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(df[col], df[f"{col}_std"])]
        else:
            out[col] = df[col].round(3)
    return out
