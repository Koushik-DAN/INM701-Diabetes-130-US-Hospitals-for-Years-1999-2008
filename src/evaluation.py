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

def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
    is_probability: bool = True,
) -> Dict[str, float]:
    
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if threshold is None:
        threshold = 0.5 if is_probability else 0.0
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

#    edge case handling
    has_both_classes = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both_classes else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both_classes else float("nan")
    brier = (
        float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0)))
        if is_probability
        else float("nan")
    )

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred))
        if has_both_classes
        else float("nan"),
        "specificity": specificity,
        "brier": brier,
        "pred_pos_rate": float(y_pred.mean()),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
