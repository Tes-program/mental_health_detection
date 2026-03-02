"""
Model Comparison Script
========================
Loads metrics from both trained models, compares them, and declares
the best model to use in production.

Usage:
    python -m models.compare_models

Run AFTER both models are trained:
    python -m models.naive_bayes
    python -m models.train_bertweet
    python -m models.compare_models
"""

import json
import logging
from pathlib import Path

from models.evaluate import compare_models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

NB_METRICS = MODEL_DIR / "naive_bayes_metrics.json"
BT_METRICS = MODEL_DIR / "bertweet_metrics.json"
BEST_MODEL_FILE = MODEL_DIR / "best_model.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("Model Comparison")
    logger.info("=" * 60)

    # Load metrics
    if not NB_METRICS.exists():
        logger.error(f"Naive Bayes metrics not found: {NB_METRICS}")
        logger.error("Run: python -m models.naive_bayes")
        return
    if not BT_METRICS.exists():
        logger.error(f"BERTweet metrics not found: {BT_METRICS}")
        logger.error("Run: python -m models.train_bertweet")
        return

    with open(NB_METRICS) as f:
        nb_metrics = json.load(f)
    with open(BT_METRICS) as f:
        bt_metrics = json.load(f)

    # Compare
    winner = compare_models(nb_metrics, bt_metrics, "Naive Bayes", "BERTweet")

    # Detailed per-class comparison
    logger.info("\nPer-class F1 comparison:")
    logger.info(f"  {'Class':15s}  {'Naive Bayes':>12s}  {'BERTweet':>12s}  {'Winner':>10s}")
    logger.info(f"  {'-'*15}  {'-'*12}  {'-'*12}  {'-'*10}")

    nb_per = nb_metrics.get("per_class", {})
    bt_per = bt_metrics.get("per_class", {})
    all_classes = sorted(set(list(nb_per.keys()) + list(bt_per.keys())))

    for cls in all_classes:
        nb_f1 = nb_per.get(cls, {}).get("f1", 0)
        bt_f1 = bt_per.get(cls, {}).get("f1", 0)
        cls_winner = "NB" if nb_f1 > bt_f1 else ("BERTweet" if bt_f1 > nb_f1 else "Tie")
        logger.info(f"  {cls:15s}  {nb_f1:12.4f}  {bt_f1:12.4f}  {cls_winner:>10s}")

    # Save best model info
    best_info = {
        "best_model": winner.lower().replace(" ", "_"),
        "naive_bayes_f1_macro": nb_metrics.get("f1_macro", 0),
        "bertweet_f1_macro": bt_metrics.get("f1_macro", 0),
        "naive_bayes_accuracy": nb_metrics.get("accuracy", 0),
        "bertweet_accuracy": bt_metrics.get("accuracy", 0),
    }

    if winner == "BERTweet":
        best_info["model_path"] = str(MODEL_DIR / "bertweet_mental_health")
        best_info["model_type"] = "bertweet"
    else:
        best_info["model_path"] = str(MODEL_DIR / "naive_bayes_model.pkl")
        best_info["model_type"] = "naive_bayes"

    with open(BEST_MODEL_FILE, "w") as f:
        json.dump(best_info, f, indent=2)

    logger.info(f"\nBest model info saved to: {BEST_MODEL_FILE}")
    logger.info(f"Production model: {best_info['model_type']} ({best_info['model_path']})")


if __name__ == "__main__":
    main()
