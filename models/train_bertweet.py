"""
BERTweet Fine-Tuning for Nigerian Mental Health Classification
================================================================
Fine-tunes vinai/bertweet-base on our labeled Nigerian dataset for
4-class mental health classification (Neutral, Depression, Anxiety, Stress).

Handles class imbalance via:
    - Weighted CrossEntropyLoss (inverse class frequency)
    - Early stopping on validation F1

Hardware:
    - Runs on GPU if available, otherwise falls back to CPU
    - For CPU-only: reduce batch size and epochs via CLI args

Usage:
    python -m models.train_bertweet
    python -m models.train_bertweet --epochs 5 --batch_size 8 --lr 2e-5

Outputs:
    models/bertweet_mental_health/       — saved model + tokenizer
    models/bertweet_metrics.json         — evaluation metrics
"""

import argparse
import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.utils.class_weight import compute_class_weight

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
MODEL_DIR = PROJECT_ROOT / "models" / "bertweet_mental_health"
METRICS_FILE = PROJECT_ROOT / "models" / "bertweet_metrics.json"

MODEL_NAME = "vinai/bertweet-base"
NUM_LABELS = 4
MAX_SEQ_LENGTH = 128  # BERTweet max is 128 tokens

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MentalHealthDataset(Dataset):
    """PyTorch Dataset for mental health text classification."""

    def __init__(self, texts, labels, tokenizer, max_length=MAX_SEQ_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Training Functions
# ---------------------------------------------------------------------------

def compute_class_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """Compute inverse frequency class weights for imbalanced data."""
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    logger.info(f"Class weights: {dict(zip(LABEL_NAMES, weights.round(3)))}")
    return torch.tensor(weights, dtype=torch.float32).to(device)


def train_one_epoch(
    model, dataloader, optimizer, scheduler, criterion, device
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        loss = criterion(outputs.logits, labels)
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_model(model, dataloader, criterion, device) -> tuple:
    """
    Evaluate model on a dataset.
    Returns: (avg_loss, y_true, y_pred, y_probs)
    """
    model.eval()
    total_loss = 0
    num_batches = 0
    all_preds = []
    all_labels = []
    all_probs = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        loss = criterion(outputs.logits, labels)
        total_loss += loss.item()
        num_batches += 1

        probs = torch.softmax(outputs.logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss, np.array(all_labels), np.array(all_preds), np.array(all_probs)


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def train_bertweet(
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    warmup_ratio: float = 0.1,
    patience: int = 3,
):
    """
    Fine-tune BERTweet on the mental health dataset.

    Args:
        epochs: Number of training epochs.
        batch_size: Batch size (reduce to 8 for CPU / low memory).
        learning_rate: Peak learning rate for AdamW.
        warmup_ratio: Fraction of steps for LR warmup.
        patience: Early stopping patience (epochs without improvement).
    """
    logger.info("=" * 60)
    logger.info("BERTweet Fine-Tuning")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    # Use text_clean (with stopwords) for BERTweet — transformers handle
    # stopwords internally through attention
    X_train = train_df["text_clean"].fillna("").astype(str).values
    y_train = train_df["label_id"].astype(int).values
    X_val = val_df["text_clean"].fillna("").astype(str).values
    y_val = val_df["label_id"].astype(int).values
    X_test = test_df["text_clean"].fillna("").astype(str).values
    y_test = test_df["label_id"].astype(int).values

    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    logger.info(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

    # ------------------------------------------------------------------
    # Datasets & DataLoaders
    # ------------------------------------------------------------------
    train_dataset = MentalHealthDataset(X_train, y_train, tokenizer)
    val_dataset = MentalHealthDataset(X_val, y_val, tokenizer)
    test_dataset = MentalHealthDataset(X_test, y_test, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    logger.info(f"Loading model: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    # ------------------------------------------------------------------
    # Class weights + Loss
    # ------------------------------------------------------------------
    class_weights = compute_class_weights(y_train, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ------------------------------------------------------------------
    # Optimizer + Scheduler
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    logger.info(f"\nHyperparameters:")
    logger.info(f"  Epochs:        {epochs}")
    logger.info(f"  Batch size:    {batch_size}")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Total steps:   {total_steps}")
    logger.info(f"  Warmup steps:  {warmup_steps}")

    # ------------------------------------------------------------------
    # Training loop with early stopping
    # ------------------------------------------------------------------
    best_val_f1 = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        logger.info(f"\n--- Epoch {epoch}/{epochs} ---")

        # Train
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        logger.info(f"  Train loss: {train_loss:.4f}")

        # Validate
        val_loss, y_val_true, y_val_pred, _ = evaluate_model(
            model, val_loader, criterion, device
        )
        val_metrics = evaluate_predictions(y_val_true, y_val_pred, LABEL_NAMES)
        val_f1 = val_metrics["f1_macro"]

        logger.info(
            f"  Val loss: {val_loss:.4f}  |  "
            f"Acc: {val_metrics['accuracy']:.4f}  |  "
            f"F1 (macro): {val_f1:.4f}"
        )

        # Check improvement
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_without_improvement = 0

            # Save best model
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            logger.info(f"  ✓ Best model saved (F1: {val_f1:.4f})")
        else:
            epochs_without_improvement += 1
            logger.info(
                f"  No improvement for {epochs_without_improvement}/{patience} epochs"
            )

        # Early stopping
        if epochs_without_improvement >= patience:
            logger.info(f"\nEarly stopping at epoch {epoch}.")
            break

    # ------------------------------------------------------------------
    # Final evaluation on test set (using best saved model)
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("Loading best model for final test evaluation...")

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)

    _, y_test_true, y_test_pred, y_test_probs = evaluate_model(
        model, test_loader, criterion, device
    )

    test_metrics = evaluate_predictions(y_test_true, y_test_pred, LABEL_NAMES)
    print_report(test_metrics, "BERTweet (Test)")

    # Save metrics
    save_metrics(test_metrics, METRICS_FILE, model_name="bertweet")

    logger.info(f"\nModel saved to: {MODEL_DIR}")
    logger.info(f"Metrics saved to: {METRICS_FILE}")

    return test_metrics


# ---------------------------------------------------------------------------
# Prediction Helper (used by API later)
# ---------------------------------------------------------------------------

def predict_text(text: str, model_dir: Path = MODEL_DIR) -> dict:
    """
    Load the fine-tuned BERTweet model and predict on a single text.

    Returns:
        dict with 'label', 'label_id', 'confidence', 'probabilities'
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    encoding = tokenizer(
        text,
        max_length=MAX_SEQ_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune BERTweet")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_bertweet(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
    )
