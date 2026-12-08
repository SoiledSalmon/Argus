"""Direct Friend/Foe classifiers (spec 5.6): the same four model families trained on the binary grouping itself,
to compare with Friend/Foe derived from the object-type prediction (D6). Still a grouping we define."""
from dataclasses import replace

import numpy as np

from radar.contracts import DataBundle, DataType
from radar.core.evaluate import friend_foe, metrics
from radar.core.models import make_predictor, train_models

FF_CLASSES, FF_FOE = ["Friend", "Foe"], frozenset({"Foe"})
FF_COLS = ["ff_accuracy", "ff_precision", "ff_recall", "ff_f1"]


def ff_labels(y: np.ndarray, bundle: DataBundle) -> np.ndarray:
    return friend_foe(y, bundle.class_names, bundle.foe_classes).astype(np.int64)


def ff_direct(dt: DataType, bundle: DataBundle, names, seed: int, cnn_epochs: int) -> tuple[dict, list[dict]]:
    """Returns (fitted binary models, rows {model, mode='direct', ff_accuracy, ff_precision, ff_recall, ff_f1})."""
    y_te = ff_labels(bundle.y_test, bundle)
    b2 = replace(bundle, y_train=ff_labels(bundle.y_train, bundle), y_test=y_te,
                 class_names=FF_CLASSES, foe_classes=FF_FOE)
    fitted, _ = train_models(dt, b2, names, seed, cnn_epochs=cnn_epochs)
    rows = []
    for n in names:
        m = metrics(y_te, make_predictor(dt, n, fitted[n])(bundle.X_test), FF_CLASSES, FF_FOE)
        rows.append({"model": n, "mode": "direct", **{k: m[k] for k in FF_COLS}})
    return fitted, rows
