"""Feature-group ablations for the classical models (spec 5.7): each group alone, all but each group, and all."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from radar.contracts import DataBundle, DataType
from radar.core.classical import build_classical, fit_classical


def ablation(dt: DataType, bundle: DataBundle, seed: int) -> list[dict]:
    """Rows {feature_set ('all' | 'only:<g>' | 'minus:<g>'), model, accuracy, macro_f1}. Features computed once."""
    F_tr, F_te = dt.features(bundle.X_train), dt.features(bundle.X_test)
    n = F_tr.shape[1]
    sets = {"all": np.arange(n)}
    for g, s in dt.feature_groups.items():
        cols = np.arange(n)[s]
        sets[f"only:{g}"] = cols
        sets[f"minus:{g}"] = np.setdiff1d(np.arange(n), cols)
    rows = []
    for name, cols in sets.items():
        for m, model in build_classical(seed).items():
            pred = fit_classical(model, F_tr[:, cols], bundle.y_train).predict(F_te[:, cols])
            rows.append({"feature_set": name, "model": m, "accuracy": float(accuracy_score(bundle.y_test, pred)),
                         "macro_f1": float(f1_score(bundle.y_test, pred, average="macro", zero_division=0))})
    return rows
