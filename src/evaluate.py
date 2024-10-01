"""
Comprehensive evaluation: calibration, threshold analysis, and error analysis.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
)
import matplotlib.pyplot as plt
import joblib
from pathlib import Path


def evaluate_model(model, test_df: pd.DataFrame, model_name: str = "model") -> dict:
    preds = model.predict(test_df["text"])
    proba = model.predict_proba(test_df["text"])[:, 1]
    labels = test_df["label"].values

    print(f"\n{'='*50}")
    print(f"Evaluation: {model_name}")
    print(f"{'='*50}")
    print(classification_report(labels, preds, target_names=["not_depressed", "depressed"]))

    return {
        "model": model_name,
        "f1_macro": round(f1_score(labels, preds, average="macro"), 4),
        "f1_depressed": round(f1_score(labels, preds, pos_label=1), 4),
        "auc_roc": round(roc_auc_score(labels, proba), 4),
        "avg_precision": round(average_precision_score(labels, proba), 4),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }


def plot_roc_comparison(results: list[dict], save_path: str = "results/roc_comparison.png"):
    """Plot ROC curves for all models side by side."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for r in results:
        ax.plot([0, 1], [r["auc_roc"], r["auc_roc"]], label=f"{r['model']} (AUC={r['auc_roc']})")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"ROC comparison saved to {save_path}")
    plt.close()


def find_optimal_threshold(proba: np.ndarray, labels: np.ndarray) -> float:
    """Find threshold maximizing F1 score — important for clinical deployment."""
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_f1, best_thresh = 0, 0.5
    for t in thresholds:
        preds = (proba >= t).astype(int)
        f1 = f1_score(labels, preds, pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    print(f"Optimal threshold: {best_thresh:.2f} (F1={best_f1:.4f})")
    return best_thresh
