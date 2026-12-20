from __future__ import annotations

import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


def get_grouped_cv(n_splits: int = 5, random_state: int = 42) -> StratifiedGroupKFold:
   
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

def get_score_vector(estimator, X) -> Tuple[np.ndarray, bool]:
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float), True
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float), False
    raise TypeError(
        f"error"
    )
