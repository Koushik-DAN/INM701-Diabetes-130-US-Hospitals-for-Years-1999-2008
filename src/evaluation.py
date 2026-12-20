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


def run_grouped_cv(
    estimator,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    groups_dev: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
    model_name: str = "Model",
) -> Dict[str, object]:
    cv = get_grouped_cv(n_splits=n_splits, random_state=random_state)
    y_dev = np.asarray(y_dev, dtype=int)
    groups_dev = np.asarray(groups_dev)

    oof_scores = np.full(len(y_dev), np.nan, dtype=float)
    fold_rows: List[Dict[str, object]] = []
    is_prob_flag = True

    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_dev, y_dev, groups=groups_dev)):
        tr_patients = set(groups_dev[tr_idx])
        va_patients = set(groups_dev[va_idx])
        assert tr_patients.isdisjoint(va_patients), (
            f"patient leakage "
        )

        model = clone(estimator)
        X_tr = X_dev.iloc[tr_idx] if isinstance(X_dev, pd.DataFrame) else X_dev[tr_idx]
        X_va = X_dev.iloc[va_idx] if isinstance(X_dev, pd.DataFrame) else X_dev[va_idx]

        t0 = time.perf_counter()
        model.fit(X_tr, y_dev[tr_idx])
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        va_scores, is_prob = get_score_vector(model, X_va)
        pred_s = time.perf_counter() - t1

        is_prob_flag = is_prob
        oof_scores[va_idx] = va_scores

        metrics = compute_metrics(y_dev[va_idx], va_scores, is_probability=is_prob)
        metrics["fold"] = fold_idx
        metrics["model"] = model_name
        metrics["fit_time_s"] = fit_s
        metrics["predict_time_s"] = pred_s
        fold_rows.append(metrics)

    assert np.isfinite(oof_scores).all(), "Missing OOF predictions after CV"
    fold_df = pd.DataFrame(fold_rows)

    summary = {
        "model": model_name,
        "is_probability": is_prob_flag,
        "pr_auc_mean": float(fold_df["pr_auc"].mean()),
        "pr_auc_std": float(fold_df["pr_auc"].std(ddof=1)),
        "roc_auc_mean": float(fold_df["roc_auc"].mean()),
        "roc_auc_std": float(fold_df["roc_auc"].std(ddof=1)),
        "f1_mean": float(fold_df["f1"].mean()),
        "f1_std": float(fold_df["f1"].std(ddof=1)),
        "recall_mean": float(fold_df["recall"].mean()),
        "precision_mean": float(fold_df["precision"].mean()),
        "balanced_acc_mean": float(fold_df["balanced_acc"].mean()),
        "brier_mean": float(fold_df["brier"].mean()) if is_prob_flag else float("nan"),
        "brier_std": float(fold_df["brier"].std(ddof=1)) if is_prob_flag else float("nan"),
        "fit_time_total_s": float(fold_df["fit_time_s"].sum()),
        "predict_time_total_s": float(fold_df["predict_time_s"].sum()),
    }

    return {
        "summary": summary,
        "fold_df": fold_df,
        "oof_scores": oof_scores,
        "is_probability": is_prob_flag,
    }
