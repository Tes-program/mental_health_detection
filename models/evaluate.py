"""
Model Evaluation Utilities
============================
Shared evaluation functions used by both Naive Bayes and BERTweet models.

Metrics: Accuracy, Precision, Recall, F1-score (macro & per-class).
Also generates confusion matrix and classification report.

Usage:
    from models.evaluate import evaluate_predictions, print_report
"""

import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)

LABEL_NAMES = ["neutral", "depression", "anxiety", "stress"]


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str] = None,
) -> dict:
    """
    Compute comprehensive evaluation metrics.

    Args:
        y_true: Ground truth label IDs (0–3).
        y_pred: Predicted label IDs (0–3).
        label_names: Human-readable label names.

    Returns:
        Dictionary with all metrics.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    # Determine which labels are actually present in the data
    present_labels = sorted(set(y_true) | set(y_pred))
    present_names = [label_names[i] for i in present_labels if i < len(label_names)]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0, labels=present_labels
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0, labels=present_labels
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0, labels=present_labels
        ),
        "precision_weighted": precision_score(
            y_true, y_pred, average="weighted", zero_division=0, labels=present_labels
        ),
        "recall_weighted": recall_score(
            y_true, y_pred, average="weighted", zero_division=0, labels=present_labels
        ),
        "f1_weighted": f1_score(
            y_true, y_pred, average="weighted", zero_division=0, labels=present_labels
        ),
    }

    # Per-class metrics
    per_class_precision = precision_score(
        y_true, y_pred, average=None, zero_division=0, labels=present_labels
    )
    per_class_recall = recall_score(
        y_true, y_pred, average=None, zero_division=0, labels=present_labels
    )
    per_class_f1 = f1_score(
        y_true, y_pred, average=None, zero_division=0, labels=present_labels
    )

    metrics["per_class"] = {}
    for i, label_idx in enumerate(present_labels):
        name = label_names[label_idx] if label_idx < len(label_names) else f"class_{label_idx}"
        metrics["per_class"][name] = {
            "precision": float(per_class_precision[i]),
            "recall": float(per_class_recall[i]),
            "f1": float(per_class_f1[i]),
        }

    # Confusion matrix
    metrics["confusion_matrix"] = confusion_matrix(
        y_true, y_pred, labels=present_labels
    ).tolist()

    # Full classification report string
    metrics["classification_report"] = classification_report(
        y_true, y_pred,
        labels=present_labels,
        target_names=present_names,
        zero_division=0,
    )

    return metrics


def print_report(metrics: dict, model_name: str = "Model"):
    """Print a formatted evaluation report to the logger."""
    logger.info(f"\n{'=' * 60}")
    logger.info(f"  {model_name} — Evaluation Report")
    logger.info(f"{'=' * 60}")
    logger.info(f"  Accuracy:           {metrics['accuracy']:.4f}")
    logger.info(f"  Precision (macro):  {metrics['precision_macro']:.4f}")
    logger.info(f"  Recall (macro):     {metrics['recall_macro']:.4f}")
    logger.info(f"  F1-score (macro):   {metrics['f1_macro']:.4f}")
    logger.info(f"  F1-score (weighted):{metrics['f1_weighted']:.4f}")
    logger.info(f"\n{metrics['classification_report']}")

    # Confusion matrix
    cm = metrics["confusion_matrix"]
    logger.info("Confusion Matrix:")
    for row in cm:
        logger.info(f"  {row}")
    logger.info("")


def save_metrics(metrics: dict, output_path: Path, model_name: str = "model"):
    """Save metrics dict to a JSON file."""
    # Convert numpy types to native Python for JSON serialization
    clean = {}
    for k, v in metrics.items():
        if k == "classification_report":
            clean[k] = v
        elif k == "confusion_matrix":
            clean[k] = v
        elif k == "per_class":
            clean[k] = v
        elif isinstance(v, (np.floating, float)):
            clean[k] = round(float(v), 4)
        else:
            clean[k] = v

    clean["model_name"] = model_name
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(clean, f, indent=2)
    logger.info(f"Metrics saved to: {output_path}")


def compare_models(metrics_a: dict, metrics_b: dict, name_a: str, name_b: str) -> str:
    """
    Compare two models and return the name of the better one (by F1 macro).
    """
    f1_a = metrics_a["f1_macro"]
    f1_b = metrics_b["f1_macro"]

    logger.info(f"\n{'=' * 60}")
    logger.info(f"  Model Comparison")
    logger.info(f"{'=' * 60}")
    logger.info(f"  {name_a:20s}  F1 (macro): {f1_a:.4f}  Accuracy: {metrics_a['accuracy']:.4f}")
    logger.info(f"  {name_b:20s}  F1 (macro): {f1_b:.4f}  Accuracy: {metrics_b['accuracy']:.4f}")

    winner = name_a if f1_a >= f1_b else name_b
    logger.info(f"\n  Winner: {winner}")
    logger.info(f"{'=' * 60}")

    return winner
