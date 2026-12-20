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


def optimise_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mode: str = "f1",
    top_k_frac: float = 0.20,
    fn_fp_cost_ratio: float = 5.0,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    base_rate = float(y_true.mean())

    if mode == "f1":
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
      
        p, r = precisions[:-1], recalls[:-1]
        denom = p + r
        f1s = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
        best_i = int(np.argmax(f1s))
        best_t = float(thresholds[best_i])
    elif mode == "top_k":
        if not (0.0 < top_k_frac < 1.0):
            raise ValueError(f"top_k_frac must be in (0, 1), got {top_k_frac}")
        best_t = float(np.quantile(y_prob, 1.0 - top_k_frac))
    elif mode == "cost_ratio":
        grid = np.unique(np.quantile(y_prob, np.linspace(0.01, 0.99, 250)))
        best_t, best_cost = 0.5, float("inf")
        n = len(y_true)
        for t in grid:
            y_pred = (y_prob >= t).astype(int)
            fp = int(((y_pred == 1) & (y_true == 0)).sum())
            fn = int(((y_pred == 0) & (y_true == 1)).sum())
            cost = (fn_fp_cost_ratio * fn + fp) / n
            if cost < best_cost:
                best_cost = cost
                best_t = float(t)
    else:
        raise ValueError(f"Unknown: {mode}")

    metrics = compute_metrics(y_true, y_prob, threshold=best_t, is_probability=True)
    metrics["mode"] = mode
    metrics["lift_over_base"] = float(metrics["precision"] / base_rate) if base_rate > 0 else float("nan")
    if mode == "cost_ratio":
        n = len(y_true)
        metrics["mean_clinical_cost"] = float(
            (fn_fp_cost_ratio * metrics["fn"] + metrics["fp"]) / n
        )
        metrics["fn_fp_cost_ratio"] = float(fn_fp_cost_ratio)
    if mode == "top_k":
        metrics["target_top_k_frac"] = float(top_k_frac)
    return metrics

def evaluate_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "quantile",
) -> Dict[str, object]:
   
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)

    brier = float(brier_score_loss(y_true, y_prob))
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy=strategy
    )

    # binary wight
    if strategy == "quantile":
        edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = len(y_true)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == len(edges) - 2 else y_prob < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))

    return {
        "brier": brier,
        "ece": float(ece),
        "prob_true": prob_true,
        "prob_pred": prob_pred,
    }



def paired_fold_test(
    scores_a: np.ndarray | List[float],
    scores_b: np.ndarray | List[float],
) -> Dict[str, float]:
   
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("not have same length")

    diff = a - b
    t_stat, t_p = stats.ttest_rel(a, b)
    if np.allclose(diff, 0.0):
        w_stat, w_p = 0.0, 1.0
    else:
        w_res = stats.wilcoxon(diff)
        w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)

    return {
        "n_folds": int(len(a)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pvalue": float(w_p),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = average_precision_score,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Dict[str, float]:
   
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(random_state)
    point = float(metric_fn(y_true, y_score))

    boot_vals = np.empty(n_boot, dtype=float)
    if groups is None:
        n = len(y_true)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_vals[b] = metric_fn(y_true[idx], y_score[idx])
    else:
        groups_arr = np.asarray(groups)
        unique_g, inv = np.unique(groups_arr, return_inverse=True)
        order = np.argsort(inv)
        counts = np.bincount(inv)
        starts = np.cumsum(np.r_[0, counts[:-1]])
        clusters = [order[s : s + c] for s, c in zip(starts, counts)]
        n_g = len(unique_g)
        for b in range(n_boot):
            sampled_g = rng.integers(0, n_g, size=n_g)
            idx = np.concatenate([clusters[g] for g in sampled_g])
            boot_vals[b] = metric_fn(y_true[idx], y_score[idx])

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_vals, [alpha, 1.0 - alpha])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "boot_std": float(boot_vals.std(ddof=1)),
    }


def subgroup_error_table(
    subgroup_series: pd.Series,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    min_n: int = 20,
) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    s = pd.Series(subgroup_series).reset_index(drop=True)

    rows: List[Dict[str, object]] = []
    for level, idxs in s.groupby(s, observed=True).groups.items():
        idx = np.asarray(idxs, dtype=int)
        if len(idx) < min_n:
            continue
        yt, yp = y_true[idx], y_prob[idx]
        m = compute_metrics(yt, yp, threshold=threshold, is_probability=True)
        fn_rate = float(m["fn"] / (m["fn"] + m["tp"])) if (m["fn"] + m["tp"]) > 0 else float("nan")
        fp_rate = float(m["fp"] / (m["fp"] + m["tn"])) if (m["fp"] + m["tn"]) > 0 else float("nan")
        rows.append(
            {
                "subgroup": level,
                "n": int(len(idx)),
                "prevalence": float(yt.mean()),
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
                "recall": m["recall"],
                "precision": m["precision"],
                "f1": m["f1"],
                "fn_rate": fn_rate,
                "fp_rate": fp_rate,
                "brier": m["brier"],
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
