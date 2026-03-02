"""
Train / Validation / Test Splitter
====================================
Splits the labeled dataset into stratified train/val/test sets
and saves them as separate CSVs for model training.

Split ratios:  70% train / 15% validation / 15% test
Stratification: by label to preserve class distribution.

Usage:
    python -m data.scripts.split_data
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "labeled_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = OUTPUT_DIR / "train.csv"
VAL_FILE = OUTPUT_DIR / "val.csv"
TEST_FILE = OUTPUT_DIR / "test.csv"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Splitting Logic
# ---------------------------------------------------------------------------

def split_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Perform stratified train/val/test split.

    If any class has too few samples for stratification, we fall back
    to non-stratified splitting with a warning.

    Returns:
        (train_df, val_df, test_df)
    """
    # Check minimum class counts for stratification
    label_counts = df["label"].value_counts()
    min_count = label_counts.min()
    min_label = label_counts.idxmin()

    # We need at least 3 samples per class to split into 3 sets
    can_stratify = min_count >= 3
    stratify_col = df["label"] if can_stratify else None

    if not can_stratify:
        logger.warning(
            f"Class '{min_label}' has only {min_count} samples. "
            f"Falling back to non-stratified split."
        )

    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED,
        stratify=stratify_col,
    )

    # Second split: val vs test (50/50 of the remaining)
    val_relative = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    stratify_temp = temp_df["label"] if can_stratify else None

    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_relative),
        random_state=RANDOM_SEED,
        stratify=stratify_temp,
    )

    return train_df, val_df, test_df


def print_split_summary(name: str, df: pd.DataFrame, total: int):
    """Print label distribution for a split."""
    pct = len(df) / total * 100
    logger.info(f"\n  {name}: {len(df)} samples ({pct:.1f}%)")
    dist = df["label"].value_counts().sort_index()
    for label, count in dist.items():
        label_pct = count / len(df) * 100
        logger.info(f"    {label:15s}: {count:5d}  ({label_pct:.1f}%)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("=" * 60)
    logger.info("Train / Validation / Test Splitter")
    logger.info("=" * 60)

    if not INPUT_FILE.exists():
        logger.error(f"Input not found: {INPUT_FILE}")
        logger.error("Run label_data.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    logger.info(f"Loaded {len(df)} labeled samples from {INPUT_FILE}")

    # Verify labels exist
    if "label" not in df.columns or "label_id" not in df.columns:
        logger.error("Dataset is missing 'label' or 'label_id' columns.")
        return

    # Drop any rows with missing labels
    before = len(df)
    df = df.dropna(subset=["label", "label_id"])
    if len(df) < before:
        logger.warning(f"Dropped {before - len(df)} rows with missing labels.")

    logger.info(f"\nOverall label distribution:")
    for label, count in df["label"].value_counts().sort_index().items():
        pct = count / len(df) * 100
        logger.info(f"  {label:15s}: {count:5d}  ({pct:.1f}%)")

    # Split
    train_df, val_df, test_df = split_dataset(df)

    # Save
    train_df.to_csv(TRAIN_FILE, index=False)
    val_df.to_csv(VAL_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    logger.info(f"\nFiles saved:")
    logger.info(f"  Train: {TRAIN_FILE}")
    logger.info(f"  Val:   {VAL_FILE}")
    logger.info(f"  Test:  {TEST_FILE}")

    # Summary
    total = len(df)
    logger.info("\n--- Split Summary ---")
    print_split_summary("Train", train_df, total)
    print_split_summary("Val", val_df, total)
    print_split_summary("Test", test_df, total)

    logger.info("\n" + "=" * 60)
    logger.info("Phase 2 complete. Ready for Phase 3 (Model Training).")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
