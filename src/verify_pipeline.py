from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluation import (
    bootstrap_metric_ci,
    evaluate_calibration,
    optimise_threshold,
    paired_fold_test,
    run_grouped_cv,
    subgroup_error_table,
)
from src.plotting import (
    apply_style,
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_degradation_curve,
    plot_horizontal_bars,
    plot_keras_learning_curves,
    plot_pr_curves,
    plot_roc_curves,
    plot_sensitivity_curve,
)
from src.preprocess import (
    ACTIVE_MED_COLS,
    build_preprocessor,
    get_hidden_no_info_codes,
    load_dev_test_data,
)



def main() -> None:
    # mac accelaret
    warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

    #  data load
    data = load_dev_test_data()
    X_dev, y_dev, g_dev = data["X_dev"], data["y_dev"], data["groups_dev"]
    X_test, y_test, g_test = data["X_test"], data["y_test"], data["groups_test"]
    hidden = get_hidden_no_info_codes(data["id_map"])

    assert data["cohort_summary"]["cohort_rows"] == 99343
    assert set(g_dev).isdisjoint(set(g_test)), " patient leakage!"
    assert len(ACTIVE_MED_COLS) == 11

    # preprocessing pipeline check
    prep = clone(build_preprocessor(hidden_codes=hidden))
    X_dev_s = X_dev.iloc[:3000].reset_index(drop=True)
    y_dev_s = y_dev[:3000]
    g_dev_s = g_dev[:3000]
    X_enc = prep.fit_transform(X_dev_s)
    assert np.isfinite(X_enc).all(), "not finite"

    #  evaluation
    pipe = Pipeline([("prep", clone(prep)), ("clf", LogisticRegression(max_iter=500))])

    res = run_grouped_cv(pipe, X_dev_s, y_dev_s, g_dev_s, n_splits=5, model_name="LogReg")

    t_f1 = optimise_threshold(y_dev_s, res["oof_scores"], mode="f1")
    t_k = optimise_threshold(y_dev_s, res["oof_scores"], mode="top_k", top_k_frac=0.20)
    t_c = optimise_threshold(y_dev_s, res["oof_scores"], mode="cost_ratio", fn_fp_cost_ratio=5.0)
    cal = evaluate_calibration(y_dev_s, res["oof_scores"])
    pt = paired_fold_test(res["fold_df"]["pr_auc"], res["fold_df"]["pr_auc"])
    ci = bootstrap_metric_ci(y_dev_s, res["oof_scores"], groups=g_dev_s, n_boot=100)

    sub = subgroup_error_table(X_dev_s["gender"], y_dev_s, res["oof_scores"], threshold=t_f1["threshold"])
    assert np.isfinite(cal["brier"]) and pt["t_pvalue"] != 0.0
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"] and len(sub) >= 2

    # plotting check
    apply_style(report_mode=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        plot_pr_curves(axes[0], y_dev_s, {"Logistic Regression": res["oof_scores"]})
        plot_roc_curves(axes[1], y_dev_s, {"Logistic Regression": res["oof_scores"]})
        plot_calibration_curves(axes[2], y_dev_s, {"Logistic Regression": res["oof_scores"]})
        fig.savefig(tmp / "curves.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4, 3.5))
        plot_confusion_matrix(ax, y_dev_s, res["oof_scores"], threshold=t_k["threshold"])
        fig.savefig(tmp / "cm.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3.5))
        plot_sensitivity_curve(ax, [5, 10, 15], [0.22, 0.28, 0.35], [0.19, 0.21, 0.20], [0.01, 0.01, 0.01])
        fig.savefig(tmp / "sens.png")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        plot_keras_learning_curves(
            axes,
            {"loss": [0.4, 0.35, 0.33], "val_loss": [0.39, 0.36, 0.36],
             "pr_auc": [0.18, 0.21, 0.22], "val_pr_auc": [0.18, 0.20, 0.20]},
        )
        fig.savefig(tmp / "keras.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3.5))
        plot_degradation_curve(ax, [0.0, 0.25, 0.5], {"Random Forest": ([0.22, 0.21, 0.19], [0.01, 0.01, 0.01])}, xlabel="Noise sigma")
        fig.savefig(tmp / "deg.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 3.5))
        plot_horizontal_bars(ax, ["A", "B"], [0.12, 0.21], [0.01, 0.01], ref_line=0.114, ref_label="Base")
        fig.savefig(tmp / "bars.png")
        plt.close(fig)

        assert all((tmp / f).exists() for f in ("curves.png", "cm.png", "sens.png", "keras.png", "deg.png", "bars.png"))

    print("preprocessing check done")
    print(f"  cohort: {data['cohort_summary']['cohort_rows']:,} rows | dev: {len(X_dev):,} | test: {len(X_test):,}")
    print(f"PR-AUC={res['summary']['pr_auc_mean']:.4f}, thres: F1={t_f1['threshold']:.3f}, Top20%={t_k['threshold']:.3f}, Cost5x={t_c['threshold']:.3f}")



if __name__ == "__main__":
    main()