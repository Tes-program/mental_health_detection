"""
ML Prediction Service
======================
Wraps the trained BERTweet and Naive Bayes models for real-time inference.
The service loads the best model on startup and keeps it warm in memory,
so each prediction call is fast (no re-loading from disk).

Usage within FastAPI:
    from api.ml_service import get_predictor

    predictor = get_predictor()
    result = predictor.predict("I don tire for this life")
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from data.scripts.preprocess import preprocess_text

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_JSON = MODELS_DIR / "best_model.json"
BERTWEET_DIR = MODELS_DIR / "bertweet_mental_health"
NB_MODEL_FILE = MODELS_DIR / "naive_bayes_model.pkl"

# Label mapping (must match training)
LABEL_NAMES = ["neutral", "depression", "anxiety", "stress"]

MAX_SEQ_LENGTH = 128


# ---------------------------------------------------------------------------
# Predictor Class
# ---------------------------------------------------------------------------

class MentalHealthPredictor:
    """
    Singleton-style predictor that holds the loaded model in memory.

    Supports two backends:
        - 'bertweet'    (PyTorch transformer)
        - 'naive_bayes' (scikit-learn pipeline from pickle)
    """

    def __init__(self):
        self.model_type: Optional[str] = None
        self.model = None
        self.tokenizer = None
        self.device = None
        self._loaded = False

    # ----- Loading -----------------------------------------------------------

    def load(self, model_type: Optional[str] = None) -> None:
        """
        Load the best model into memory.

        If *model_type* is not provided, reads ``models/best_model.json``
        to decide.  Supported values: ``"bertweet"`` or ``"naive_bayes"``.
        """
        if model_type is None:
            model_type = self._read_best_model_config()

        model_type = model_type.lower().strip()
        logger.info("Loading model: %s", model_type)

        if model_type == "bertweet":
            self._load_bertweet()
        elif model_type in ("naive_bayes", "naivebayes", "nb"):
            self._load_naive_bayes()
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.model_type = model_type
        self._loaded = True
        logger.info("Model '%s' loaded successfully.", model_type)

    def _read_best_model_config(self) -> str:
        """Read best_model.json and return the model type string."""
        if not BEST_MODEL_JSON.exists():
            logger.warning(
                "best_model.json not found — defaulting to 'bertweet'."
            )
            return "bertweet"

        with open(BEST_MODEL_JSON, "r") as f:
            config = json.load(f)

        return config.get("model_type", "bertweet")

    def _load_bertweet(self) -> None:
        """Load BERTweet model + tokenizer onto GPU/CPU."""
        # Auto-download from HuggingFace if model files are missing
        if not (BERTWEET_DIR / "config.json").exists():
            logger.info("Model not found locally — downloading from HuggingFace ...")
            try:
                from scripts.download_model import ensure_model_exists
                ensure_model_exists()
            except Exception as e:
                logger.error("Failed to download model: %s", e)
                raise FileNotFoundError(
                    f"BERTweet model not found at {BERTWEET_DIR} and auto-download failed. "
                    f"Run: python -m scripts.download_model"
                ) from e

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        logger.info("BERTweet device: %s", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(BERTWEET_DIR), use_fast=False
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(BERTWEET_DIR)
        )
        self.model.to(self.device)
        self.model.eval()

    def _load_naive_bayes(self) -> None:
        """Load the scikit-learn Naive Bayes pipeline from pickle."""
        import pickle

        if not NB_MODEL_FILE.exists():
            raise FileNotFoundError(
                f"Naive Bayes model not found at {NB_MODEL_FILE}"
            )

        with open(NB_MODEL_FILE, "rb") as f:
            self.model = pickle.load(f)

        self.device = None
        self.tokenizer = None

    # ----- Prediction -------------------------------------------------------

    def predict(self, text: str) -> dict:
        """
        Run the full pipeline on *text* and return classification results.

        Pipeline:
            1. Preprocess (Pidgin normalization, cleaning, etc.)
            2. Model inference
            3. Return label, confidence & per-class probabilities

        Returns:
            dict with keys: label, label_id, confidence, probabilities
        """
        if not self._loaded:
            raise RuntimeError(
                "Model not loaded. Call predictor.load() first."
            )

        # Preprocess ── keep stopwords for BERTweet, remove for NB
        remove_sw = self.model_type in ("naive_bayes", "naivebayes", "nb")
        clean_text = preprocess_text(
            text,
            do_normalize_pidgin=True,
            do_remove_stopwords=remove_sw,
            do_lowercase=True,
        )

        if self.model_type == "bertweet":
            return self._predict_bertweet(clean_text)
        else:
            return self._predict_naive_bayes(clean_text)

    def _predict_bertweet(self, text: str) -> dict:
        """Run BERTweet inference."""
        encoding = self.tokenizer(
            text,
            max_length=MAX_SEQ_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids, attention_mask=attention_mask
            )
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

        label_id = int(np.argmax(probs))

        return {
            "label": LABEL_NAMES[label_id],
            "label_id": label_id,
            "confidence": float(probs[label_id]),
            "probabilities": {
                LABEL_NAMES[i]: float(p) for i, p in enumerate(probs)
            },
        }

    def _predict_naive_bayes(self, text: str) -> dict:
        """Run Naive Bayes inference."""
        probs = self.model.predict_proba([text])[0]
        label_id = int(np.argmax(probs))

        return {
            "label": LABEL_NAMES[label_id],
            "label_id": label_id,
            "confidence": float(probs[label_id]),
            "probabilities": {
                LABEL_NAMES[i]: float(p) for i, p in enumerate(probs)
            },
        }

    # ----- Utilities ---------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def get_model_info(self) -> dict:
        """Return metadata about the currently loaded model."""
        return {
            "model_type": self.model_type,
            "is_loaded": self._loaded,
            "device": str(self.device) if self.device else "cpu",
            "labels": LABEL_NAMES,
        }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_predictor: Optional[MentalHealthPredictor] = None


def get_predictor() -> MentalHealthPredictor:
    """
    Return the global predictor instance (lazy-initialized).

    The first call loads the best model; subsequent calls reuse it.
    """
    global _predictor
    if _predictor is None or not _predictor.is_loaded:
        _predictor = MentalHealthPredictor()
        _predictor.load()
    return _predictor


def reload_predictor(model_type: Optional[str] = None) -> MentalHealthPredictor:
    """
    Force-reload the predictor (e.g. after retraining).
    """
    global _predictor
    _predictor = MentalHealthPredictor()
    _predictor.load(model_type=model_type)
    return _predictor
