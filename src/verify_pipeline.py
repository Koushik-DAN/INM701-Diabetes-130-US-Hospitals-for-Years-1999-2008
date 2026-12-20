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