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


def apply_style(report_mode: bool = False) -> None:
   
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300 if report_mode else 200,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": LIGHT_GREY,
            "axes.labelcolor": GREY,
            "axes.labelsize": 10,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": INK,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#e7e7e7",
            "grid.linewidth": 0.7,
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def save_fig(
    fig: plt.Figure,
    name: str,
    subdir: str | None = None,
    dpi: int | None = None,
    show: bool = True,
    root: Path | None = None,
) -> Path:
    
    base = (root or find_repo_root()) / "figures"
    out_dir = base / subdir if subdir else base
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / name
    save_kwargs = {"bbox_inches": "tight"}
    if dpi is not None:
        save_kwargs["dpi"] = dpi
    fig.savefig(out_path, **save_kwargs)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out_path


def _color_for(name: str, idx: int) -> str:
    return MODEL_COLORS.get(name, PALETTE[idx % len(PALETTE)])



def plot_pr_curves(
    ax: plt.Axes,
    y_true: np.ndarray,
    model_scores: Mapping[str, np.ndarray],
    title: str = "Precision-Recall Curves",
) -> plt.Axes:
    y_true = np.asarray(y_true, dtype=int)
    base_rate = float(y_true.mean())

    for idx, (name, scores) in enumerate(model_scores.items()):
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(
            rec,
            prec,
            linewidth=2.0,
            color=_color_for(name, idx),
            label=f"{name} (PR-AUC = {ap:.3f})",
        )

    ax.axhline(
        base_rate,
        color=LIGHT_GREY,
        linestyle="--",
        linewidth=1.3,
        label=f"No-skill baseline ({base_rate:.3f})",
    )
    ax.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
        xlabel="Recall (Sensitivity)",
        ylabel="Precision (Positive Predictive Value)",
        title=title,
    )
    ax.legend(loc="upper right")
    return ax

def plot_roc_curves(
    ax: plt.Axes,
    y_true: np.ndarray,
    model_scores: Mapping[str, np.ndarray],
    title: str = "ROC Curves",
) -> plt.Axes:
    
    y_true = np.asarray(y_true, dtype=int)

    for idx, (name, scores) in enumerate(model_scores.items()):
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        ax.plot(
            fpr,
            tpr,
            linewidth=2.0,
            color=_color_for(name, idx),
            label=f"{name} (ROC-AUC = {auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], color=LIGHT_GREY, linestyle="--", linewidth=1.3, label="Chance (0.500)")
    ax.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
        xlabel="False Positive",
        ylabel="True Positive Rate (Recall)",
        title=title,
    )
    ax.legend(loc="lower right")
    return ax


def plot_calibration_curves(
    ax: plt.Axes,
    y_true: np.ndarray,
    model_probs: Mapping[str, np.ndarray],
    n_bins: int = 10,
    title: str = "Calibration Curve",
) -> plt.Axes:
   
    y_true = np.asarray(y_true, dtype=int)
    ax.plot([0, 1], [0, 1], color=LIGHT_GREY, linestyle="--", linewidth=1.3, label="Perfect calibration")

    for idx, (name, probs) in enumerate(model_probs.items()):
        cal = evaluate_calibration(y_true, probs, n_bins=n_bins, strategy="quantile")
        ax.plot(
            cal["prob_pred"],
            cal["prob_true"],
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            color=_color_for(name, idx),
            label=f"{name} (Brier={cal['brier']:.3f}, ECE={cal['ece']:.3f})",
        )

    ax.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
        xlabel="Mean Predicted Probability",
        ylabel="Fraction of <30 Readmissions",
        title=title,
    )
    ax.legend(loc="upper left")
    return ax


def plot_confusion_matrix(
    ax: plt.Axes,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    title: str = "Confusion Matrix",
    class_labels: Tuple[str, str] = ("Not <30 (0)", "Readmitted <30 (1)"),
) -> plt.Axes:

    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(2):
        for j in range(2):
            text_color = "white" if cm_pct[i, j] > 0.55 else INK
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({100.0 * cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xticks([0, 1], class_labels)
    ax.set_yticks([0, 1], class_labels)
    ax.set(
        xlabel=f"Predicted (threshold = {threshold:.3f})",
        ylabel="True Label",
        title=title,
    )
    ax.grid(False)
    return ax



def plot_sensitivity_curve(
    ax: plt.Axes,
    param_values: Sequence[float],
    train_mean: Sequence[float],
    val_mean: Sequence[float],
    val_std: Sequence[float] | None = None,
    xlabel: str = "Hyperparameter",
    ylabel: str = "PR-AUC (Average Precision)",
    title: str = "Parameter Sensitivity",
) -> plt.Axes:
    
    x = np.arange(len(param_values))
    val_arr = np.asarray(val_mean, dtype=float)
    ax.plot(x, train_mean, marker="s", linestyle="--", color=GREY, linewidth=1.6, label="Train CV")
    ax.plot(x, val_arr, marker="o", color=BLUE, linewidth=2.2, label="Validation CV")
    if val_std is not None:
        std_arr = np.asarray(val_std, dtype=float)
        ax.fill_between(x, val_arr - std_arr, val_arr + std_arr, color=BLUE, alpha=0.16)

    ax.set_xticks(x, [str(v) for v in param_values])
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(loc="best")
    return ax



def plot_keras_learning_curves(
    axes: Sequence[plt.Axes],
    history: Mapping[str, Sequence[float]],
    title_prefix: str = "",
) -> None:
   
    epochs = np.arange(1, len(history["loss"]) + 1)
    prefix = f"{title_prefix} — " if title_prefix else ""

    # cross entropy loss
    axes[0].plot(epochs, history["loss"], color=BLUE, linewidth=2.0, label="Train loss")
    if "val_loss" in history:
        axes[0].plot(epochs, history["val_loss"], color=ORANGE, linewidth=2.0, label="Validation loss")
    axes[0].set(xlabel="Epoch", ylabel="Cross Entropy Loss", title=f"{prefix}Training vs Validation Loss")
    axes[0].legend(loc="upper right")

    # pr-auc
    pr_key = "pr_auc" if "pr_auc" in history else next(k for k in history if "pr" in k and not k.startswith("val_"))
    val_pr_key = f"val_{pr_key}"
    axes[1].plot(epochs, history[pr_key], color=BLUE, linewidth=2.0, label="Train PR-AUC")
    if val_pr_key in history:
        axes[1].plot(epochs, history[val_pr_key], color=ORANGE, linewidth=2.0, label="Validation PR-AUC")
    axes[1].set(xlabel="Epoch", ylabel="PR-AUC", title=f"{prefix}Training vs Validation PR-AUC")
    axes[1].legend(loc="lower right")


def plot_degradation_curve(
    ax: plt.Axes,
    x_vals: Sequence[float],
    model_curves: Mapping[str, Tuple[Sequence[float], Sequence[float] | None]],
    xlabel: str,
    ylabel: str = "PR-AUC",
    title: str = "Robustness Curve",
) -> plt.Axes:
    
    x = np.asarray(x_vals, dtype=float)
    for idx, (name, (means, stds)) in enumerate(model_curves.items()):
        m = np.asarray(means, dtype=float)
        color = _color_for(name, idx)
        ax.plot(x, m, marker="o", linewidth=2.0, color=color, label=name)
        if stds is not None:
            s = np.asarray(stds, dtype=float)
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.14)

    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(loc="best")
    return ax



def plot_horizontal_bars(
    ax: plt.Axes,
    labels: Sequence[str],
    values: Sequence[float],
    errors: Sequence[float] | None = None,
    xlabel: str = "Score",
    ylabel: str = "",
    title: str = "",
    color: str = BLUE,
    ref_line: float | None = None,
    ref_label: str | None = None,
) -> plt.Axes:
    y = np.arange(len(labels))
    ax.barh(y, values, xerr=errors, height=0.62, color=color, ecolor=INK, capsize=3)
    if ref_line is not None:
        ax.axvline(ref_line, color=ORANGE, linestyle="--", linewidth=1.4, label=ref_label)
        if ref_label:
            ax.legend(loc="lower right")
    ax.set_yticks(y, labels)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(axis="y", visible=False)
    return ax
