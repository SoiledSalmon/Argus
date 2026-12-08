"""SAR data type: synthetic MSTAR-style chips plus real Kaggle MSTAR and SAMPLE sources, each with its protocols (D5, D11-D13)."""
import numpy as np
from sklearn.model_selection import train_test_split
from matplotlib.figure import Figure

from radar.contracts import DataBundle, DataType
from radar.sar.cnn import SarCNN, cnn_input
from radar.datadir import data_dir
from radar.sar.features import sar_features
from radar.sar.real import KAGGLE_CLASSES, KAGGLE_FOE, SAMPLE_CLASSES, SAMPLE_FOE, load_kaggle, load_sample
from radar.sar.synth import CLASS_NAMES, FOE, apply_speckle, make_clean

TRAIN_PER_CLASS, TEST_PER_CLASS = 200, 60
TEST_DEPRESSION = 15.0  # MSTAR standard protocol: train at 17°, test at 15°


def _split(per_class: int, rng: np.random.Generator, aspect_range=(0.0, 360.0)):
    y = np.repeat(np.arange(len(CLASS_NAMES)), per_class).astype(np.int64)
    aspects = rng.uniform(*aspect_range, len(y))
    clean = make_clean(y, aspects, rng)
    noisy = apply_speckle(clean, rng.uniform(0, 1, len(y)), rng)  # train across the full speckle range (D9)
    return y, aspects, clean, noisy


def _check_split(y_train, y_test, class_names, source, split):
    for part, yy in (("train", y_train), ("test", y_test)):
        for i, name in enumerate(class_names):
            if not (yy == i).any():
                raise ValueError(f"{source}/{split}: class {name} has no {part} samples")


class SarData(DataType):
    name = "sar"
    perturbation = "speckle strength"
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    splits = {"synthetic": ["standard", "aspect_holdout"], "mstar_kaggle": ["standard"],
              "sample": ["standard", "sim2real", "aspect_holdout"]}
    foe_note = {"synthetic": "Foe = T62, T72, ZSU234, 2S1, BMP2; the rest are friend. "
                             "An arbitrary grouping of object types (D6), not independent ground truth.",
                "mstar_kaggle": "Foe = T62, ZSU_23_4, 2S1; the rest are friend. An arbitrary grouping that "
                                "follows D6 where the classes overlap; not independent ground truth.",
                "sample": "Foe = 2S1, BMP2, T72, ZSU23; friend = BTR70, M1, M2, M35, M548, M60. An arbitrary "
                          "grouping that follows D6 where the classes overlap; not independent ground truth."}
    feature_groups = {"hog": slice(0, 1764), "glcm": slice(1764, 1772), "stats": slice(1772, 1778)}  # sar_features layout

    def load(self, source="synthetic", seed=0, split="standard"):
        if source not in self.splits:
            raise ValueError(f"unknown SAR source: {source!r}; known: {list(self.splits)}")
        if split not in self.splits[source]:
            raise ValueError(f"SAR source {source!r} has no split {split!r}; known: {self.splits[source]}")
        if source == "mstar_kaggle":
            return self._load_kaggle(seed)
        if source == "sample":
            return self._load_sample(split)
        r_tr, r_te = np.random.default_rng(seed).spawn(2)
        hold = split == "aspect_holdout"  # train on aspects 0-180 deg, test on the unseen 180-360 deg
        y_tr, asp_tr, _, X_tr = _split(TRAIN_PER_CLASS, r_tr, (0.0, 180.0) if hold else (0.0, 360.0))
        y_te, asp_te, clean_te, X_te = _split(TEST_PER_CLASS, r_te, (180.0, 360.0) if hold else (0.0, 360.0))
        protocol = ("aspect holdout: train at aspect 0-180 deg, test at unseen 180-360 deg" if hold
                    else "train and test at aspect 0-360 deg")
        return DataBundle(X_tr, y_tr, X_te, y_te, list(CLASS_NAMES), FOE, X_test_clean=clean_te,
                          meta_test={"aspect_deg": asp_te, "depression_deg": np.full(len(y_te), TEST_DEPRESSION)},
                          meta_train={"aspect_deg": asp_tr},
                          source_note=f"Synthetic MSTAR-style chips: {TRAIN_PER_CLASS}/{TEST_PER_CLASS} per class "
                                      f"train/test, speckle 0-1 (D5); {protocol}.")

    def _load_kaggle(self, seed):
        X, y, skipped = load_kaggle(data_dir() / "mstar_kaggle8")
        tr, te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
        counts = ", ".join(f"{c} {int((y == i).sum())}" for i, c in enumerate(KAGGLE_CLASSES))
        note = (f"Real MSTAR chips (Kaggle 'MSTAR dataset 8 classes'), {len(y)} unique vehicle chips: {counts}. "
                f"Byte-exact '(copy)' duplicates and the SLICY calibration target removed; skipped {skipped} "
                "unreadable file(s). Grey channel, centre 50% crop, resized to 64x64. Stratified 75/25 split "
                "(seeded). No aspect/depression metadata; robustness noise is added on top of real chips.")
        return DataBundle(X[tr], y[tr], X[te], y[te], list(KAGGLE_CLASSES), KAGGLE_FOE, source_note=note)

    def _load_sample(self, split):
        X, y, meta, skipped = load_sample(data_dir() / "sample")
        real = meta["synthetic"] == 0
        if split == "standard":
            tr, te = real & (meta["depression_deg"] == 17), real & (meta["depression_deg"] < 17)
            protocol = "depression protocol: train on real chips at 17 deg, test on real chips at 14-16 deg"
        elif split == "sim2real":
            tr, te = ~real, real
            protocol = "sim-to-real: train on all simulated chips, test on all measured chips"
        else:
            tr, te = real & (meta["aspect_deg"] < 45), real & (meta["aspect_deg"] >= 45)
            protocol = "aspect holdout: train on real chips at aspect 10-44 deg, test at unseen 45-79 deg"
        _check_split(y[tr], y[te], SAMPLE_CLASSES, "sample", split)
        note = (f"SAMPLE dataset (AFRL; measured MSTAR chips paired with simulated ones), 10 vehicle classes, "
                f"{int(real.sum())} measured + {int((~real).sum())} simulated chips, aspect 10-79 deg, depression "
                f"14-17 deg; QPM PNGs resized to 64x64. Protocol: {protocol} ({int(tr.sum())} train / "
                f"{int(te.sum())} test). Robustness noise is added on top of real chips."
                + (f" Skipped {skipped} unreadable file(s)." if skipped else ""))
        return DataBundle(X[tr], y[tr], X[te], y[te], list(SAMPLE_CLASSES), SAMPLE_FOE, source_note=note,
                          meta_train={k: v[tr] for k, v in meta.items()}, meta_test={k: v[te] for k, v in meta.items()})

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
