"""Real SAR datasets (D13), read from data/ (gitignored). Every chip comes out as (64, 64) float32 in [0, 1]."""
import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
from skimage.io import imread
from skimage.transform import resize

SIZE = 64

# Kaggle "MSTAR dataset 8 classes" minus SLICY (a calibration reflector, not a vehicle; its chips are visibly
# lower-resolution, so a model could spot it from image quality alone).
KAGGLE_URL = "https://www.kaggle.com/datasets/atreyamajumdar/mstar-dataset-8-classes"
KAGGLE_CLASSES = ["2S1", "BRDM_2", "BTR_60", "D7", "T62", "ZIL131", "ZSU_23_4"]
KAGGLE_FOE = frozenset({"T62", "ZSU_23_4", "2S1"})  # follows D6 where the classes overlap; arbitrary


def _missing(folder: Path, how: str) -> FileNotFoundError:
    return FileNotFoundError(f"real data not found at {folder}. To get it: {how}")


def _kaggle_chip(f: Path) -> np.ndarray:
    a = imread(f)
    a = a[..., 0] if a.ndim == 3 else a
    s = a.shape[0]
    a = a[s // 4: s - s // 4, s // 4: s - s // 4]  # centre 50%: the 368 px image is an upscaled, padded chip
    return resize(a.astype(np.float32) / 255.0, (SIZE, SIZE), anti_aliasing=True).astype(np.float32)


def load_kaggle(root: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """root = data/mstar_kaggle8. Returns X (N, 64, 64), y (N,) indexing KAGGLE_CLASSES, number of files skipped
    as unreadable. '(copy)' files (byte-exact duplicates) and SLICY are excluded; MD5 dedup is a second guard."""
    base = Path(root) / "Padded_imgs"
    if not base.is_dir():
        raise _missing(Path(root), f"download {KAGGLE_URL} and unzip it into data/mstar_kaggle8/ "
                                   "(so that data/mstar_kaggle8/Padded_imgs/<CLASS>/ exists)")
    files = [(c, f) for c, name in enumerate(KAGGLE_CLASSES)
             for f in sorted((base / name).glob("*")) if f.is_file() and "copy" not in f.name.lower()]
    key = hashlib.md5("|".join(f"{f.relative_to(base)}:{f.stat().st_size}" for _, f in files).encode()).hexdigest()
    cache = Path(root) / ".argus_cache.npz"
    if cache.exists():
        z = np.load(cache)
        if str(z["key"]) == key:
            return z["X"], z["y"], int(z["skipped"])
    X, y, seen, skipped = [], [], set(), 0
    for c, f in files:
        digest = hashlib.md5(f.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        try:
            X.append(_kaggle_chip(f))
        except Exception as e:  # noqa: BLE001 (any decode failure means: skip this file, keep the dataset)
            warnings.warn(f"skipping unreadable image {f.name}: {e}")
            skipped += 1
            continue
        y.append(c)
    X, y = np.stack(X), np.array(y, np.int64)
    np.savez_compressed(cache, X=X, y=y, skipped=skipped, key=key)
    return X, y, skipped


# SAMPLE (Lewis et al., AFRL): measured MSTAR chips paired with simulated ones; depression and aspect in filenames.
SAMPLE_URL = "https://github.com/benjaminlewis-afrl/SAMPLE_dataset_public"
SAMPLE_CLASSES = ["2S1", "BMP2", "BTR70", "M1", "M2", "M35", "M548", "M60", "T72", "ZSU23"]
SAMPLE_FOE = frozenset({"2S1", "BMP2", "T72", "ZSU23"})  # D6 where classes overlap; other US vehicles friend
_SAMPLE_RE = re.compile(r"_(real|synth)_.*elevDeg_(\d+)_azCenter_(\d+)")


def load_sample(root: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], int]:
    """root = data/sample. Returns X (N, 64, 64), y indexing SAMPLE_CLASSES, meta {aspect_deg, depression_deg,
    synthetic (0 real / 1 simulated)} parsed from the QPM PNG filenames, and the number of unreadable files skipped."""
    base = Path(root) / "png_images" / "qpm"
    if not base.is_dir():
        raise _missing(Path(root), f"git clone {SAMPLE_URL} data/sample, then delete data/sample/.git and "
                                   "data/sample/mat_files (only png_images/ is used; ~83 MB remains)")
    X, y, asp, dep, syn, skipped = [], [], [], [], [], 0
    for kind in ("real", "synth"):
        for c, name in enumerate(SAMPLE_CLASSES):
            for f in sorted((base / kind / name.lower()).glob("*.png")):
                m = _SAMPLE_RE.search(f.name)
                if not m:
                    warnings.warn(f"skipping {f.name}: no depression/aspect in its name")
                    continue
                try:
                    a = imread(f).astype(np.float32) / 255.0
                    X.append(resize(a, (SIZE, SIZE), anti_aliasing=True).astype(np.float32))
                except Exception as e:  # one bad file must not abort a run (Review Focus 2)
                    warnings.warn(f"skipping unreadable image {f.name}: {e}")
                    skipped += 1
                    continue
                y.append(c)
                syn.append(int(m.group(1) == "synth"))
                dep.append(float(m.group(2)))
                asp.append(float(m.group(3)))
    if not X:
        raise _missing(Path(root), f"no SAMPLE PNGs under {base}; clone {SAMPLE_URL} into data/sample")
    meta = {"aspect_deg": np.array(asp), "depression_deg": np.array(dep), "synthetic": np.array(syn, np.int64)}
    return np.stack(X), np.array(y, np.int64), meta, skipped
