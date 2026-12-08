"""The three classical models, shared across data types (D7)."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from radar.core.device import device


def build_classical(seed: int) -> dict:
    return {
        "svm": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False)),  # Platt-scaled confidences
        "rf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
        # GPU when available (D15); max_bin 64: ~6x faster on 1.8k HOG features, same accuracy (0.832 vs 0.835)
        "xgb": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", max_bin=64,
                             device=device().type, random_state=seed),
    }


def fit_classical(model, F, y):
    """Fit. The SVM's calibration folds are shuffled (rows arrive ordered by class, so unshuffled folds hold out
    whole object classes and can flip a Friend/Foe sigmoid) and shrink to the smallest class so small splits train."""
    if hasattr(model, "named_steps") and "calibratedclassifiercv" in model.named_steps:
        smallest = int(np.bincount(y)[np.unique(y)].min())
        if smallest < 2:
            raise ValueError("SVM calibration needs at least 2 training samples in every class")
        model.set_params(calibratedclassifiercv__cv=StratifiedKFold(min(5, smallest), shuffle=True, random_state=0))
    model.fit(F, y)
    if isinstance(model, XGBClassifier):
        model.set_params(device="cpu")  # predict and save for the CPU: the app never needs a GPU
    return model
