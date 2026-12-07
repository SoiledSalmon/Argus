"""SAR data type (P1): synthetic MSTAR-style chips now; real MSTAR arrives as a new `source` in week 1 (D5, D11)."""
import numpy as np
from sklearn.model_selection import train_test_split
from matplotlib.figure import Figure

from radar.contracts import DataBundle, DataType
from radar.sar.cnn import SarCNN, cnn_input
from radar.datadir import data_dir
from radar.sar.features import sar_features
from radar.sar.real import KAGGLE_CLASSES, KAGGLE_FOE, load_kaggle
from radar.sar.synth import CLASS_NAMES, FOE, apply_speckle, make_clean

TRAIN_PER_CLASS, TEST_PER_CLASS = 200, 60
TEST_DEPRESSION = 15.0  # MSTAR standard protocol: train at 17°, test at 15°


def _split(per_class: int, rng: np.random.Generator):
    y = np.repeat(np.arange(len(CLASS_NAMES)), per_class).astype(np.int64)
    aspects = rng.uniform(0, 360, len(y))
    clean = make_clean(y, aspects, rng)
    noisy = apply_speckle(clean, rng.uniform(0, 1, len(y)), rng)  # train across the full speckle range (D9)
    return y, aspects, clean, noisy


class SarData(DataType):
    name = "sar"
    perturbation = "speckle strength"
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    splits = {"synthetic": ["standard"], "mstar_kaggle": ["standard"]}
    foe_note = {"synthetic": "Foe = T62, T72, ZSU234, 2S1, BMP2; the rest are friend. "
                             "An arbitrary grouping of object types (D6), not independent ground truth.",
                "mstar_kaggle": "Foe = T62, ZSU_23_4, 2S1; the rest are friend. An arbitrary grouping that "
                                "follows D6 where the classes overlap; not independent ground truth."}
    feature_groups = {}

    def load(self, source="synthetic", seed=0, split="standard"):
        if source not in self.splits:
            raise ValueError(f"unknown SAR source: {source!r}; known: {list(self.splits)}")
        if split not in self.splits[source]:
            raise ValueError(f"SAR source {source!r} has no split {split!r}; known: {self.splits[source]}")
        if source == "mstar_kaggle":
            return self._load_kaggle(seed)
        r_tr, r_te = np.random.default_rng(seed).spawn(2)
        y_tr, _, _, X_tr = _split(TRAIN_PER_CLASS, r_tr)
        y_te, asp_te, clean_te, X_te = _split(TEST_PER_CLASS, r_te)
        return DataBundle(X_tr, y_tr, X_te, y_te, list(CLASS_NAMES), FOE, X_test_clean=clean_te,
                          meta_test={"aspect_deg": asp_te, "depression_deg": np.full(len(y_te), TEST_DEPRESSION)},
                          source_note=f"Synthetic MSTAR-style chips: {TRAIN_PER_CLASS}/{TEST_PER_CLASS} per class "
                                      "train/test, aspect 0-360 deg, speckle 0-1 (D5).")

    def _load_kaggle(self, seed):
        X, y, skipped = load_kaggle(data_dir() / "mstar_kaggle8")
        tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
        counts = ", ".join(f"{c} {int((y == i).sum())}" for i, c in enumerate(KAGGLE_CLASSES))
        note = (f"Real MSTAR chips (Kaggle 'MSTAR dataset 8 classes'), {len(y)} unique vehicle chips: {counts}. "
                f"Byte-exact '(copy)' duplicates and the SLICY calibration target removed; skipped {skipped} "
                "unreadable file(s). Grey channel, centre 50% crop, resized to 64x64. Stratified 75/25 split "
                "(seeded). No aspect/depression metadata; robustness noise is added on top of real chips.")
        return DataBundle(X[tr], y[tr], X[te], y[te], list(KAGGLE_CLASSES), KAGGLE_FOE, source_note=note)

    def features(self, X):
        return sar_features(X)

    def to_cnn_input(self, X):
        return cnn_input(X)

    def build_cnn(self, n_classes):
        return SarCNN(n_classes)

    def perturb(self, X, level, seed):
        return apply_speckle(X, level, np.random.default_rng(seed))

    def render(self, x):
        fig = Figure(figsize=(4, 4))
        ax = fig.add_subplot()
        ax.imshow(x, cmap="gray", vmin=0, vmax=1)
        ax.set(xticks=[], yticks=[])
        return fig
