"""
Naive Bayes Baseline Classifier
==================================
Trains a TF-IDF + Multinomial Naive Bayes pipeline for mental health
classification as a baseline to compare against BERTweet.

Handles class imbalance via:
    - Class-weighted loss (complement Naive Bayes)
    - Optional SMOTE oversampling
    - Evaluation on both validation and test sets

Usage:
    python -m models.naive_bayes

Outputs:
    models/naive_bayes_model.pkl        — trained sklearn pipeline
    models/naive_bayes_metrics.json     — evaluation metrics
"""

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from models.evaluate import (
    evaluate_predictions,
    print_report,
    save_metrics,
    LABEL_NAMES,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "naive_bayes_model.pkl"
METRICS_FILE = MODEL_DIR / "naive_bayes_metrics.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model Building
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """
    Build a TF-IDF + Complement Naive Bayes pipeline.

    ComplementNB is better than MultinomialNB for imbalanced datasets —
    it estimates parameters from the *complement* of each class, which
    reduces the bias toward majority classes.
    """
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=15000,     # vocabulary size
            ngram_range=(1, 2),     # unigrams + bigrams
            min_df=2,               # ignore very rare terms
            max_df=0.95,            # ignore very common terms
            sublinear_tf=True,      # apply log normalization to TF
            strip_accents="unicode",
        )),
        ("clf", ComplementNB(
            alpha=0.5,              # Laplace smoothing (tuned down from 1.0)
            norm=True,              # L2-normalize weights — helps with imbalance
        )),
    ])
    return pipeline


def train_naive_bayes():
    """Full training and evaluation pipeline."""
    logger.info("=" * 60)
    logger.info("Naive Bayes Baseline Training")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Use the stopword-removed text for Naive Bayes (better with BoW models)
    X_train = train_df["text_clean_no_sw"].fillna("").astype(str)
    y_train = train_df["label_id"].astype(int)

    X_val = val_df["text_clean_no_sw"].fillna("").astype(str)
    y_val = val_df["label_id"].astype(int)

    X_test = test_df["text_clean_no_sw"].fillna("").astype(str)
    y_test = test_df["label_id"].astype(int)

    logger.info(f"\nTrain label distribution:")
    for label_id, name in enumerate(LABEL_NAMES):
        count = (y_train == label_id).sum()
        logger.info(f"  {name}: {count}")

    # ------------------------------------------------------------------
    # Compute sample weights (inverse class frequency)
    # ------------------------------------------------------------------
    sample_weights = compute_sample_weight("balanced", y_train)
    logger.info("\nUsing balanced sample weights for class imbalance.")

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    logger.info("\nTraining TF-IDF + ComplementNB pipeline...")
    pipeline = build_pipeline()

    # ComplementNB doesn't accept sample_weight in fit directly through
    # the pipeline, so we fit the vectorizer first, then the classifier
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    X_train_tfidf = tfidf.fit_transform(X_train)
    clf.fit(X_train_tfidf, y_train, sample_weight=sample_weights)

    logger.info("Training complete.")
    logger.info(f"Vocabulary size: {len(tfidf.vocabulary_)}")

    # ------------------------------------------------------------------
    # Evaluate on Validation Set
    # ------------------------------------------------------------------
    logger.info("\n--- Validation Set Results ---")
    X_val_tfidf = tfidf.transform(X_val)
    y_val_pred = clf.predict(X_val_tfidf)

    val_metrics = evaluate_predictions(y_val, y_val_pred, LABEL_NAMES)
    print_report(val_metrics, "Naive Bayes (Validation)")

    # ------------------------------------------------------------------
    # Evaluate on Test Set
    # ------------------------------------------------------------------
    logger.info("\n--- Test Set Results ---")
    X_test_tfidf = tfidf.transform(X_test)
    y_test_pred = clf.predict(X_test_tfidf)

    test_metrics = evaluate_predictions(y_test, y_test_pred, LABEL_NAMES)
    print_report(test_metrics, "Naive Bayes (Test)")

    # ------------------------------------------------------------------
    # Save model and metrics
    # ------------------------------------------------------------------
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(pipeline, f)
    logger.info(f"\nModel saved to: {MODEL_FILE}")

    save_metrics(test_metrics, METRICS_FILE, model_name="naive_bayes")

    # ------------------------------------------------------------------
    # Feature importance — top features per class
    # ------------------------------------------------------------------
    logger.info("\n--- Top Predictive Features per Class ---")
    feature_names = np.array(tfidf.get_feature_names_out())

    # For ComplementNB, lower feature_log_prob_ = more predictive for that class
    # (it uses complement counts, so the interpretation is inverted)
    for class_id, class_name in enumerate(LABEL_NAMES):
        if class_id >= clf.feature_log_prob_.shape[0]:
            continue
        # Negate because complement: lower complement prob = more indicative
        scores = -clf.feature_log_prob_[class_id]
        top_indices = scores.argsort()[-10:][::-1]
        top_features = [(feature_names[i], round(scores[i], 3)) for i in top_indices]
        logger.info(f"  {class_name}: {[f[0] for f in top_features]}")

    return pipeline, test_metrics


# ---------------------------------------------------------------------------
# Prediction Helper (used by API later)
# ---------------------------------------------------------------------------

def predict_text(text: str, model_path: Path = MODEL_FILE) -> dict:
    """
    Load the saved model and predict on a single text.

    Returns:
        dict with 'label', 'label_id', 'confidence', 'probabilities'
    """
    with open(model_path, "rb") as f:
        pipeline = pickle.load(f)

    probs = pipeline.predict_proba([text])[0]
    label_id = int(np.argmax(probs))

    return {
        "label": LABEL_NAMES[label_id],
        "label_id": label_id,
        "confidence": float(probs[label_id]),
        "probabilities": {
            LABEL_NAMES[i]: float(p) for i, p in enumerate(probs)
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_naive_bayes()
