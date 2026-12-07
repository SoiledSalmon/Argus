"""The three classical models, shared across data types (D7)."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def build_classical(seed: int) -> dict:
    return {
        "svm": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False)),  # Platt-scaled confidences
        "rf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
        "xgb": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=seed),
    }


def fit_classical(model, F, y):
    """Fit, shrinking the SVM's calibration folds to the smallest class (5 by default) so small splits still train."""
    if hasattr(model, "named_steps") and "calibratedclassifiercv" in model.named_steps:
        smallest = int(np.bincount(y)[np.unique(y)].min())
        if smallest < 2:
            raise ValueError("SVM calibration needs at least 2 training samples in every class")
        model.set_params(calibratedclassifiercv__cv=min(5, smallest))
    return model.fit(F, y)
