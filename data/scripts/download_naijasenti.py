"""
NaijaSenti Dataset Downloader
==============================
Downloads the AfriSenti Nigerian Pidgin (pcm) sentiment data directly
from the official GitHub repository, bypassing HuggingFace entirely.

Both HausaNLP/NaijaSenti-Twitter and HausaNLP/AfriSenti-Twitter on
HuggingFace use outdated loading scripts that the datasets library no
longer supports. The raw TSV files on GitHub work perfectly.

Source: https://github.com/afrisenti-semeval/afrisent-semeval-2023

Usage:
    python -m data.scripts.download_naijasenti
"""

import io
import logging
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DATA_DIR / "naijasenti_raw.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Raw GitHub URLs for Nigerian Pidgin (pcm) TSV files
# ---------------------------------------------------------------------------

GITHUB_BASE = (
    "https://raw.githubusercontent.com/"
    "afrisenti-semeval/afrisent-semeval-2023/main"
)

# SubtaskA has labelled train/dev/test splits — exactly what we need
PCM_FILES = {
    "train": f"{GITHUB_BASE}/SubtaskA/train/pcm_train.tsv",
    "dev":   f"{GITHUB_BASE}/SubtaskA/dev/pcm_dev.tsv",
    "test":  f"{GITHUB_BASE}/SubtaskA/test/pcm_test.tsv",
}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_naijasenti() -> pd.DataFrame:
    """
    Download Nigerian Pidgin sentiment data directly from GitHub.

    TSV columns:
        ID      — unique tweet identifier
        tweet   — the tweet text
        label   — sentiment: positive / negative / neutral
    """
    all_rows = []

    for split_name, url in PCM_FILES.items():
        logger.info(f"Downloading {split_name} split from GitHub...")

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
        except requests.RequestException as e:
            logger.error(f"  Failed to download {split_name}: {e}")
            continue

        try:
            df = pd.read_csv(
                io.StringIO(response.text),
                sep="\t",
                dtype=str,          # keep everything as string initially
            )
        except Exception as e:
            logger.error(f"  Failed to parse {split_name} TSV: {e}")
            continue

        df["split"] = split_name
        df["source_language"] = "pcm"
        df["source_dataset"] = "AfriSenti-NaijaSenti"

        all_rows.append(df)
        logger.info(f"  → {split_name}: {len(df)} samples | columns: {list(df.columns)}")

    if not all_rows:
        logger.warning("No data was downloaded. Check your internet connection.")
        return pd.DataFrame()

    combined = pd.concat(all_rows, ignore_index=True)
    logger.info(f"Total samples loaded: {len(combined)}")
    return combined


# ---------------------------------------------------------------------------
# Label Mapping
# ---------------------------------------------------------------------------

def map_sentiment_to_mental_health(label: str) -> str:
    """
    Map AfriSenti sentiment labels to a preliminary mental health category.

    negative  →  potential_concern  (candidate for depression/anxiety/stress)
    positive  →  neutral
    neutral   →  neutral

    This is a rough initial mapping — Phase 2 will apply a more
    sophisticated labelling pipeline.
    """
    if str(label).lower().strip() == "negative":
        return "potential_concern"
    return "neutral"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("=" * 60)
    logger.info("NaijaSenti Dataset Downloader (via GitHub)")
    logger.info("=" * 60)

    df = download_naijasenti()

    if df.empty:
        logger.error("No data to save. Exiting.")
        return

    # Standardize column names — TSV uses "tweet" not "text"
    rename_map = {}
    for col in df.columns:
        col_lower = col.lower()
        if col_lower in ("tweet", "sentence", "text"):
            rename_map[col] = "text"
        elif col_lower in ("label", "sentiment"):
            rename_map[col] = "sentiment_label"
    df.rename(columns=rename_map, inplace=True)

    # Add preliminary mental health mapping
    if "sentiment_label" in df.columns:
        df["mental_health_category"] = df["sentiment_label"].apply(
            map_sentiment_to_mental_health
        )

    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Saved to: {OUTPUT_FILE}")
    logger.info(f"Shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")

    if "sentiment_label" in df.columns:
        logger.info("Sentiment distribution:")
        logger.info(f"\n{df['sentiment_label'].value_counts().to_string()}")

    if "mental_health_category" in df.columns:
        logger.info("Mental health category distribution:")
        logger.info(f"\n{df['mental_health_category'].value_counts().to_string()}")


if __name__ == "__main__":
    main()