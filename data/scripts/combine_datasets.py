"""
Dataset Combiner — Merge Tweets + NaijaSenti into Unified Dataset
==================================================================
Takes the raw tweet CSV and the NaijaSenti CSV, normalizes columns,
and produces a single unified dataset at data/processed/combined_dataset.csv.

Usage:
    python -m data.scripts.combine_datasets

Prerequisites:
    - Run collect_tweets.py   →  data/raw/tweets_raw.csv
    - Run download_naijasenti.py  →  data/raw/naijasenti_raw.csv
"""

import logging
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TWEETS_FILE = RAW_DIR / "tweets_raw.csv"
NAIJASENTI_FILE = RAW_DIR / "naijasenti_raw.csv"
OUTPUT_FILE = PROCESSED_DIR / "combined_dataset.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Unified column schema
# ---------------------------------------------------------------------------
# text               — the tweet / post text
# source             — "twitter_scrape" | "naijasenti"
# source_language    — language tag (en, pcm, etc.)
# sentiment_label    — original sentiment if available
# mental_health_cat  — preliminary category (set in Phase 2)
# collected_at       — timestamp of collection
# ---------------------------------------------------------------------------

UNIFIED_COLUMNS = [
    "text",
    "source",
    "source_language",
    "sentiment_label",
    "mental_health_category",
    "collected_at",
]


def load_tweets() -> pd.DataFrame:
    """Load and normalize the scraped tweets CSV."""
    if not TWEETS_FILE.exists():
        logger.warning(f"Tweets file not found: {TWEETS_FILE}. Skipping.")
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    df = pd.read_csv(TWEETS_FILE, dtype={"tweet_id": str})
    logger.info(f"Loaded {len(df)} scraped tweets.")

    # Normalize to unified schema
    unified = pd.DataFrame()
    unified["text"] = df["text"]
    unified["source"] = "twitter_scrape"
    unified["source_language"] = df.get("lang", "unknown")
    unified["sentiment_label"] = None  # no sentiment yet
    unified["mental_health_category"] = None  # to be labeled in Phase 2
    unified["collected_at"] = df.get("collected_at", None)

    return unified


def load_naijasenti() -> pd.DataFrame:
    """Load and normalize the NaijaSenti CSV."""
    if not NAIJASENTI_FILE.exists():
        logger.warning(f"NaijaSenti file not found: {NAIJASENTI_FILE}. Skipping.")
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    df = pd.read_csv(NAIJASENTI_FILE)
    logger.info(f"Loaded {len(df)} NaijaSenti samples.")

    # Normalize to unified schema
    unified = pd.DataFrame()
    unified["text"] = df["text"]
    unified["source"] = "naijasenti"
    unified["source_language"] = df.get("source_language", "pcm")
    unified["sentiment_label"] = df.get("sentiment_label", None)
    unified["mental_health_category"] = df.get("mental_health_category", None)
    unified["collected_at"] = None

    return unified


def combine_datasets() -> pd.DataFrame:
    """Load both sources, combine, deduplicate, and return unified DataFrame."""
    tweets_df = load_tweets()
    naija_df = load_naijasenti()

    combined = pd.concat([tweets_df, naija_df], ignore_index=True)
    logger.info(f"Combined dataset (before dedup): {len(combined)} rows")

    # Drop exact duplicate texts
    before = len(combined)
    combined.drop_duplicates(subset="text", keep="first", inplace=True)
    logger.info(f"Removed {before - len(combined)} duplicate texts.")

    # Drop rows with empty text
    combined.dropna(subset=["text"], inplace=True)
    combined = combined[combined["text"].str.strip() != ""]

    # Reset index
    combined.reset_index(drop=True, inplace=True)
    logger.info(f"Final combined dataset: {len(combined)} rows")

    return combined


def main():
    logger.info("=" * 60)
    logger.info("Dataset Combiner")
    logger.info("=" * 60)

    combined = combine_datasets()

    if combined.empty:
        logger.error(
            "No data available to combine. "
            "Run collect_tweets.py and/or download_naijasenti.py first."
        )
        return

    # Save
    combined.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Unified dataset saved to: {OUTPUT_FILE}")

    # Summary
    logger.info("\n--- Dataset Summary ---")
    logger.info(f"Total rows: {len(combined)}")
    logger.info(f"Sources:\n{combined['source'].value_counts().to_string()}")
    logger.info(f"Languages:\n{combined['source_language'].value_counts().to_string()}")

    if combined["mental_health_category"].notna().any():
        logger.info(
            f"Mental health categories:\n"
            f"{combined['mental_health_category'].value_counts().to_string()}"
        )
    else:
        logger.info("Mental health categories: Not yet labeled (Phase 2)")


if __name__ == "__main__":
    main()
