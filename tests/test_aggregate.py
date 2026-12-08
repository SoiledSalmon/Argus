from dataclasses import replace

import numpy as np
import pandas as pd

from radar.core.aggregate import mean_std
from radar.core.models import subsample
from radar.core.robustness import pooled_breakdown
from radar.registry import DATA_TYPES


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


def test_aggregate_keeps_column_order_and_non_numeric_keys():
    a = pd.DataFrame({"model": ["rf"], "mode": ["direct"], "ff_accuracy": [0.9], "ff_f1": [0.8]})
    out = mean_std([a, a], ["model", "mode"])
    assert list(out.columns) == ["model", "mode", "ff_accuracy", "ff_accuracy_std", "ff_f1", "ff_f1_std"]


def test_pooled_breakdown_bins_all_seeds_once():
    b = subsample(DATA_TYPES["sar"].load("synthetic", 0), 4, 6, seed=0)
    parts = []
    for s in (0, 1):
        meta = {"aspect_deg": np.random.default_rng(s).uniform(0, 360, len(b.y_test))}
        pred = b.y_test.copy()
        pred[: s * 10] = (pred[: s * 10] + 1) % 10        # seed 1 gets 10 wrong
        parts.append((replace(b, meta_test=meta), {"u": pred}))
    bd = pooled_breakdown(parts)
    assert bd.n.sum() == 2 * len(b.y_test) and len(bd) == 8
    assert np.isclose((bd.accuracy * bd.n).sum(), 2 * len(b.y_test) - 10)
