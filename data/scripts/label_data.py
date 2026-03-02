"""
Mental Health Labeling Script
==============================
Labels each text into one of four categories:
    0 = Neutral
    1 = Depression
    2 = Anxiety
    3 = Stress

Labeling strategy:
    1. Twitter-scraped tweets: use the keyword category they matched
       (depression_english → Depression, etc.)
    2. NaijaSenti data: use a keyword/pattern-based heuristic on the text
       to assign mental health categories. Texts with no signal stay Neutral.
    3. Apply Pidgin phrase detection from pidgin_normalizer for additional
       signal on NaijaSenti / unlabeled data.

Usage:
    python -m data.scripts.label_data
"""

import re
import logging
from pathlib import Path

import pandas as pd
import numpy as np

from data.scripts.pidgin_normalizer import get_pidgin_mental_health_signals

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "preprocessed_dataset.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "labeled_dataset.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Label encoding
LABEL_MAP = {
    "neutral": 0,
    "depression": 1,
    "anxiety": 2,
    "stress": 3,
}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}

# ---------------------------------------------------------------------------
# Keyword-based Heuristic Rules
# ---------------------------------------------------------------------------
# These patterns are applied to the CLEANED text (lowercased).
# They are ordered by specificity — if a text matches multiple categories,
# the first match with the highest signal count wins.

DEPRESSION_PATTERNS = [
    r"\b(depress(ed|ion|ing)?)\b",
    r"\b(hopeless|worthless|meaningless)\b",
    r"\b(suicid(e|al))\b",
    r"\bi (want|wanna) to die\b",
    r"\b(empty inside|feel empty)\b",
    r"\bhate my life\b",
    r"\bcan.?t go on\b",
    r"\bnothing makes me happy\b",
    r"\bgive(n)? up\b",
    r"\bno reason to live\b",
    r"\b(self[- ]?harm|cut(ting)? myself)\b",
    r"\btired of (this )?life\b",
    r"\btired of living\b",
    r"\bjust existing\b",
    r"\bwhat is the point\b",
    r"\bdo not want to wake up\b",
    r"\bfeeling empty\b",
    r"\bnot happy\b",
    r"\bheart(break| is hurting)\b",
    r"\bnot alright\b",
    r"\bproblem in my mind\b",
    r"\boverthinking has killed\b",
]

ANXIETY_PATTERNS = [
    r"\b(anxi(ous|ety))\b",
    r"\bpanic attack\b",
    r"\bcan.?t stop worrying\b",
    r"\bheart (keeps )?(racing|race|is racing)\b",
    r"\b(restless|overthink(ing)?)\b",
    r"\blosing my mind\b",
    r"\bcan.?t (breathe|sleep)\b",
    r"\bfear(ful)?\b",
    r"\bafraid of tomorrow\b",
    r"\bmind cannot rest\b",
    r"\bthinking too much\b",
    r"\bgo crazy\b",
    r"\bshaking\b",
    r"\bnervous\b",
    r"\bworr(y|ied|ying)\b",
    r"\binsomnia\b",
    r"\bcannot sleep\b",
]

STRESS_PATTERNS = [
    r"\b(stress(ed|ful|ing)?)\b",
    r"\b(overwhelm(ed|ing)?)\b",
    r"\b(burnout|burn(ed|ing)? out)\b",
    r"\btoo much pressure\b",
    r"\bcan.?t cope\b",
    r"\bbreak(ing)? down\b",
    r"\bneed a break\b",
    r"\bexhaust(ed|ing|ion)\b",
    r"\bmental health\b",
    r"\bkilling me\b",
    r"\bheadache.+stress\b",
    r"\bstress.+headache\b",
    r"\btired\b",
    r"\bhustle|hustling\b",
    r"\bpressure\b",
    r"\bcannot bear this burden\b",
    r"\bbody is not made of wood\b",
    r"\bthis country has finished\b",
    r"\bproblems never end\b",
    r"\bhustling has torn\b",
    r"\bhad enough\b",
]


def count_pattern_matches(text: str, patterns: list[str]) -> int:
    """Count how many patterns match in the text."""
    count = 0
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            count += 1
    return count


def classify_text_heuristic(raw_text: str, clean_text: str) -> tuple[str, float]:
    """
    Classify a single text using keyword heuristics + Pidgin phrase detection.

    Uses both the raw text (for Pidgin detection) and clean text (for
    English pattern matching).

    Returns:
        (label_name, confidence) — e.g., ("depression", 0.75)
        confidence is a rough score: (matches / max_possible) capped at 1.0
    """
    # Count English-pattern matches on cleaned text
    dep_score = count_pattern_matches(clean_text, DEPRESSION_PATTERNS)
    anx_score = count_pattern_matches(clean_text, ANXIETY_PATTERNS)
    str_score = count_pattern_matches(clean_text, STRESS_PATTERNS)

    # Add Pidgin phrase signals from raw text
    pidgin_signals = get_pidgin_mental_health_signals(raw_text)
    dep_score += len(pidgin_signals["depression"]) * 2  # weight Pidgin matches higher
    anx_score += len(pidgin_signals["anxiety"]) * 2
    str_score += len(pidgin_signals["stress"]) * 2

    scores = {
        "depression": dep_score,
        "anxiety": anx_score,
        "stress": str_score,
    }

    max_score = max(scores.values())

    if max_score == 0:
        return "neutral", 0.0

    # Pick the category with the highest score
    best_label = max(scores, key=scores.get)

    # Confidence: ratio of top score to a reasonable max (5 matches = very confident)
    confidence = min(max_score / 5.0, 1.0)

    return best_label, round(confidence, 3)


# ---------------------------------------------------------------------------
# Labeling Logic
# ---------------------------------------------------------------------------

def label_from_twitter_category(category: str) -> str:
    """
    Map the Twitter scrape 'category' field to our mental health label.

    categories look like: depression_english, anxiety_pidgin, stress_english, etc.
    """
    if not isinstance(category, str):
        return None

    cat_lower = category.lower()

    if "depression" in cat_lower:
        return "depression"
    elif "anxiety" in cat_lower:
        return "anxiety"
    elif "stress" in cat_lower:
        return "stress"
    elif "general" in cat_lower:
        return None  # needs heuristic classification
    return None


def label_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply labeling to the entire preprocessed dataset.

    Strategy:
        1. For Twitter-scraped data that has a 'category' column in the
           raw tweets file, use that directly.
        2. For all other data, apply heuristic classification.
        3. Texts with no signal are labeled 'neutral'.
    """
    df = df.copy()

    # Load raw tweets to get category mapping
    raw_tweets_file = PROJECT_ROOT / "data" / "raw" / "tweets_raw.csv"
    tweet_categories = {}
    if raw_tweets_file.exists():
        raw_tw = pd.read_csv(raw_tweets_file, dtype={"tweet_id": str})
        # Build a text→category lookup (some texts may appear slightly different
        # after scraping vs combined, so we use the first 80 chars as key)
        for _, row in raw_tw.iterrows():
            if isinstance(row.get("text"), str) and isinstance(row.get("category"), str):
                key = row["text"][:80].lower().strip()
                tweet_categories[key] = row["category"]
        logger.info(f"Loaded {len(tweet_categories)} tweet→category mappings from raw data.")

    labels = []
    confidences = []

    for idx, row in df.iterrows():
        raw_text = str(row.get("text", ""))
        clean_text = str(row.get("text_clean", raw_text))
        source = str(row.get("source", ""))

        label = None
        confidence = 0.0

        # Strategy 1: Use Twitter category if available
        if source == "twitter_scrape":
            key = raw_text[:80].lower().strip()
            category = tweet_categories.get(key)
            if category:
                label = label_from_twitter_category(category)
                if label:
                    confidence = 0.9  # high confidence — matched search query

        # Strategy 2: Heuristic classification for unlabeled texts
        if label is None:
            label, confidence = classify_text_heuristic(raw_text, clean_text)

        labels.append(label)
        confidences.append(confidence)

    df["label"] = labels
    df["label_confidence"] = confidences
    df["label_id"] = df["label"].map(LABEL_MAP)

    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("=" * 60)
    logger.info("Mental Health Labeling Script")
    logger.info("=" * 60)

    if not INPUT_FILE.exists():
        logger.error(f"Input not found: {INPUT_FILE}")
        logger.error("Run preprocess.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    logger.info(f"Loaded {len(df)} rows from {INPUT_FILE}")

    df = label_dataset(df)

    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Saved labeled data to: {OUTPUT_FILE}")

    # Distribution report
    logger.info("\n--- Label Distribution ---")
    dist = df["label"].value_counts()
    for label_name, count in dist.items():
        pct = count / len(df) * 100
        logger.info(f"  {label_name:15s}: {count:6d}  ({pct:.1f}%)")

    logger.info(f"\nTotal labeled samples: {len(df)}")

    # Confidence stats
    non_neutral = df[df["label"] != "neutral"]
    if len(non_neutral) > 0:
        logger.info(f"\nNon-neutral samples: {len(non_neutral)}")
        logger.info(f"Avg confidence (non-neutral): {non_neutral['label_confidence'].mean():.3f}")

    # Show samples per category
    logger.info("\n--- Samples per Category ---")
    for label_name in LABEL_MAP.keys():
        subset = df[df["label"] == label_name]
        if len(subset) == 0:
            continue
        logger.info(f"\n[{label_name.upper()}] ({len(subset)} samples)")
        for _, row in subset.head(3).iterrows():
            logger.info(f"  text: {str(row['text_clean'])[:100]}")
            logger.info(f"  conf: {row['label_confidence']}")


if __name__ == "__main__":
    main()
