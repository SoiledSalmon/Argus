"""Tiny on-disk copies of the real datasets' layouts, for loader tests and quick runs without the real data."""
from pathlib import Path

import numpy as np
from skimage.io import imsave

KAGGLE_DIRS = ["2S1", "BRDM_2", "BTR_60", "D7", "T62", "ZIL131", "ZSU_23_4"]
SAMPLE_DIRS = ["2s1", "bmp2", "btr70", "m1", "m2", "m35", "m548", "m60", "t72", "zsu23"]


def _chip(rng, size: int, cls: int, rgb: bool) -> np.ndarray:
    """Noise plus a class-dependent bright blob, so quick models have something to learn."""
    a = rng.uniform(0, 60, (size, size))
    c = size // 2 + int((cls - 4) * size / 40)
    a[c - size // 16:c + size // 16, size // 2 - size // 12:size // 2 + size // 12] = 230
    a = a.astype(np.uint8)
    return np.repeat(a[..., None], 3, 2) if rgb else a


def make_kaggle_tree(root: Path, n_per_class: int = 8) -> Path:
    """root/Padded_imgs/<CLASS>/HB*.JPG (368x368 RGB), plus per class one '(copy)' duplicate, a SLICY folder
    and one corrupt file. Returns root."""
    rng = np.random.default_rng(0)
    base = Path(root) / "Padded_imgs"
    for c, name in enumerate(KAGGLE_DIRS + ["SLICY"]):
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            imsave(d / f"HB{c:02d}{i:03d}.JPG", _chip(rng, 368, c, True), check_contrast=False)
        (d / f"HB{c:02d}000 (copy).JPG").write_bytes((d / f"HB{c:02d}000.JPG").read_bytes())
    (base / "D7" / "bad.JPG").write_bytes(b"not a jpeg")
    return Path(root)


def make_sample_tree(root: Path, n_per_class: int = 15) -> Path:
    """root/png_images/qpm/{real,synth}/<cls>/<cls>_<kind>_A_elevDeg_<15..17>_azCenter_<10..79>_22_serial_x.png
    (128x128 uint8). Every class has depression 17 and < 17, and aspect < 45 and >= 45. Returns root."""
    rng = np.random.default_rng(1)
    for kind in ("real", "synth"):
        for c, name in enumerate(SAMPLE_DIRS):
            d = Path(root) / "png_images" / "qpm" / kind / name
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                elev, az = (15, 16, 17)[i % 3], 10 + (i * 69) // max(n_per_class - 1, 1)
                imsave(d / f"{name}_{kind}_A_elevDeg_{elev:03d}_azCenter_{az:03d}_22_serial_{i}.png",
                       _chip(rng, 128, c, False), check_contrast=False)
    return Path(root)


def make_data_root(root: Path) -> Path:
    """A RADAR_DATA folder holding both fixture datasets."""
    make_kaggle_tree(Path(root) / "mstar_kaggle8")
    make_sample_tree(Path(root) / "sample")
    return Path(root)
