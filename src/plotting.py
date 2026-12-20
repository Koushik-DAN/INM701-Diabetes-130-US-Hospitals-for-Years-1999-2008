from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.evaluation import evaluate_calibration
from src.preprocess import find_repo_root


BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
GREY = "#666666"
LIGHT_GREY = "#c2c2c2"
TEAL = "#1b9e77"
PURPLE = "#7570b3"
RED = "#c9302f"

PALETTE = [BLUE, ORANGE, TEAL, PURPLE, GREY, RED]


MODEL_COLORS: Dict[str, str] = {
    "Dummy (Stratified)": LIGHT_GREY,
    "Dummy (Most Frequent)": LIGHT_GREY,
    "Dummy": LIGHT_GREY,
    "Logistic Regression": GREY,
    "Random Forest": BLUE,
    "Keras MLP": ORANGE,
    "Linear SVM": TEAL,
    "Decision Tree": PURPLE,
}