"""
Text Preprocessing Pipeline for Nigerian Mental Health Detection
=================================================================
Handles Nigerian English, Pidgin, slang, emojis, code-switching,
URLs, mentions, hashtags, and repeated characters using NLTK.

Usage:
    # As a module
    from data.scripts.preprocess import preprocess_text, preprocess_dataframe

    clean = preprocess_text("I don tire for this life 😭😭😭 https://t.co/abc")

    # As a script — preprocesses the combined dataset
    python -m data.scripts.preprocess
"""

import re
import string
import logging
from pathlib import Path

import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Local imports
from data.scripts.pidgin_normalizer import normalize_pidgin

# ---------------------------------------------------------------------------
# NLTK Setup
# ---------------------------------------------------------------------------
# Download required NLTK data (idempotent — skips if already present)
for resource in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(resource, quiet=True)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "combined_dataset.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "preprocessed_dataset.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Custom stop words — we keep negation words (no, not, nor, don't, can't, etc.)
# because they are critical for sentiment / mental health detection.
ENGLISH_STOPS = set(stopwords.words("english"))
KEEP_WORDS = {
    "no", "not", "nor", "don", "don't", "doesn't", "didn't", "won't",
    "wouldn't", "couldn't", "shouldn't", "can't", "cannot", "isn't",
    "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't",
    "never", "nothing", "nobody", "nowhere", "neither",
    "against", "very", "too", "more", "most",
}
STOP_WORDS = ENGLISH_STOPS - KEEP_WORDS

# ---------------------------------------------------------------------------
# Emoji Handling
# ---------------------------------------------------------------------------
# Map emotionally relevant emojis to text tokens the model can learn from.
# We convert key emojis to descriptive tokens rather than just removing them.

EMOJI_MAP = {
    "😢": " sadness ",
    "😭": " crying ",
    "😞": " disappointed ",
    "😔": " sadness ",
    "😩": " exhausted ",
    "😫": " tired ",
    "😰": " anxious ",
    "😨": " fearful ",
    "😱": " screaming ",
    "😤": " frustrated ",
    "😡": " angry ",
    "🤬": " angry ",
    "😠": " angry ",
    "💔": " heartbreak ",
    "🥺": " pleading ",
    "😿": " crying ",
    "🤒": " sick ",
    "🤕": " hurt ",
    "🤮": " disgusted ",
    "😵": " dizzy ",
    "🥴": " woozy ",
    "😮‍💨": " exhausted ",
    "🫠": " melting ",
    "😶‍🌫️": " foggy ",
    "🥲": " hiding_pain ",
    "😊": " happy ",
    "😄": " happy ",
    "😁": " happy ",
    "🥰": " loved ",
    "❤️": " love ",
    "💪": " strong ",
    "🙏": " prayer ",
    "😴": " sleepy ",
    "💀": " dead ",       # Nigerian slang: "I'm dead" = extreme reaction
    "🔥": " fire ",
    "😍": " loving ",
    "🤝": " handshake ",
    "👏": " clapping ",
    "🫡": " respect ",
}


def replace_emojis(text: str) -> str:
    """Replace emotionally meaningful emojis with text tokens."""
    for emoji_char, replacement in EMOJI_MAP.items():
        text = text.replace(emoji_char, replacement)
    return text


# ---------------------------------------------------------------------------
# Regex Patterns (compiled once for performance)
# ---------------------------------------------------------------------------
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")  # keep the word, drop the #
RT_PATTERN = re.compile(r"^RT\s+", re.IGNORECASE)
EXTRA_SPACES = re.compile(r"\s{2,}")
REPEATED_CHARS = re.compile(r"(.)\1{2,}")    # 3+ repeated chars → 2
REPEATED_WORDS = re.compile(r"\b(\w+)(\s+\1){2,}\b", re.IGNORECASE)
NON_ASCII_JUNK = re.compile(r"[^\x00-\x7F\u00C0-\u024F\u1E00-\u1EFF]+")  # strip remaining non-latin


# ---------------------------------------------------------------------------
# Core Preprocessing Functions
# ---------------------------------------------------------------------------

def clean_urls(text: str) -> str:
    """Remove URLs."""
    return URL_PATTERN.sub(" ", text)


def clean_mentions(text: str) -> str:
    """Remove @mentions."""
    return MENTION_PATTERN.sub(" ", text)


def clean_hashtags(text: str) -> str:
    """Convert #hashtag → hashtag (keep the word)."""
    return HASHTAG_PATTERN.sub(r"\1", text)


def clean_rt(text: str) -> str:
    """Remove RT prefix."""
    return RT_PATTERN.sub("", text)


def reduce_repeated_chars(text: str) -> str:
    """Reduce 3+ repeated characters to 2 (e.g., 'sooo' → 'soo')."""
    return REPEATED_CHARS.sub(r"\1\1", text)


def reduce_repeated_words(text: str) -> str:
    """Reduce 3+ repeated words to 1 (e.g., 'no no no no' → 'no')."""
    return REPEATED_WORDS.sub(r"\1", text)


def clean_punctuation(text: str) -> str:
    """Remove excessive punctuation but keep single instances."""
    # Reduce repeated punctuation (!!!! → !)
    text = re.sub(r"([!?.]){2,}", r"\1", text)
    # Remove other stray punctuation
    text = re.sub(r"[{}]".format(re.escape(string.punctuation.replace("'", ""))), " ", text)
    return text


def remove_non_ascii(text: str) -> str:
    """Remove remaining non-ASCII characters (after emoji conversion)."""
    return NON_ASCII_JUNK.sub(" ", text)


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove stop words, keeping negation and intensity words."""
    return [t for t in tokens if t not in STOP_WORDS]


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def preprocess_text(
    text: str,
    do_normalize_pidgin: bool = True,
    do_remove_stopwords: bool = False,
    do_lowercase: bool = True,
) -> str:
    """
    Full preprocessing pipeline for a single text string.

    Pipeline order:
        1. Remove RT prefix
        2. Remove URLs
        3. Remove @mentions
        4. Clean hashtags (keep word)
        5. Replace meaningful emojis with tokens
        6. Remove remaining non-ASCII characters
        7. Normalize Pidgin → English
        8. Lowercase
        9. Reduce repeated characters
        10. Reduce repeated words
        11. Clean punctuation
        12. Tokenize → optional stopword removal → rejoin
        13. Collapse whitespace

    Args:
        text: Raw input text.
        do_normalize_pidgin: Apply Pidgin→English normalization.
        do_remove_stopwords: Remove English stop words (off by default
                             for transformer models; useful for Naive Bayes).
        do_lowercase: Convert to lowercase.

    Returns:
        Cleaned text string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Step 1–4: Remove noise
    text = clean_rt(text)
    text = clean_urls(text)
    text = clean_mentions(text)
    text = clean_hashtags(text)

    # Step 5–6: Emoji handling
    text = replace_emojis(text)
    text = remove_non_ascii(text)

    # Step 7: Pidgin normalization
    if do_normalize_pidgin:
        text = normalize_pidgin(text)

    # Step 8: Lowercase
    if do_lowercase:
        text = text.lower()

    # Step 9–11: Text cleanup
    text = reduce_repeated_chars(text)
    text = reduce_repeated_words(text)
    text = clean_punctuation(text)

    # Step 12: Tokenization + optional stopword removal
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()

    if do_remove_stopwords:
        tokens = remove_stopwords(tokens)

    text = " ".join(tokens)

    # Step 13: Collapse whitespace
    text = EXTRA_SPACES.sub(" ", text).strip()

    return text


def preprocess_dataframe(
    df: pd.DataFrame,
    text_column: str = "text",
    do_normalize_pidgin: bool = True,
    do_remove_stopwords: bool = False,
) -> pd.DataFrame:
    """
    Apply preprocessing to an entire DataFrame.

    Adds two new columns:
        - text_clean: fully preprocessed text
        - text_clean_no_sw: preprocessed + stopwords removed (for Naive Bayes)

    Args:
        df: Input DataFrame with a text column.
        text_column: Name of the column containing raw text.
        do_normalize_pidgin: Apply Pidgin normalization.
        do_remove_stopwords: Remove stopwords in text_clean column.

    Returns:
        DataFrame with added columns.
    """
    df = df.copy()

    logger.info(f"Preprocessing {len(df)} texts...")

    # Full preprocessing (for BERTweet — keeps stopwords)
    df["text_clean"] = df[text_column].apply(
        lambda x: preprocess_text(
            x,
            do_normalize_pidgin=do_normalize_pidgin,
            do_remove_stopwords=False,
        )
    )

    # Stopword-removed version (for Naive Bayes / TF-IDF)
    df["text_clean_no_sw"] = df[text_column].apply(
        lambda x: preprocess_text(
            x,
            do_normalize_pidgin=do_normalize_pidgin,
            do_remove_stopwords=True,
        )
    )

    # Drop rows where cleaned text is empty
    before = len(df)
    df = df[df["text_clean"].str.strip().astype(bool)]
    dropped = before - len(df)
    if dropped:
        logger.info(f"Dropped {dropped} rows with empty text after cleaning.")

    df.reset_index(drop=True, inplace=True)
    logger.info(f"Preprocessing complete. {len(df)} texts remain.")

    return df


# ---------------------------------------------------------------------------
# Script Entry Point
# ---------------------------------------------------------------------------

def main():
    logger.info("=" * 60)
    logger.info("Text Preprocessing Pipeline")
    logger.info("=" * 60)

    if not INPUT_FILE.exists():
        logger.error(f"Input file not found: {INPUT_FILE}")
        logger.error("Run combine_datasets.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    logger.info(f"Loaded {len(df)} rows from {INPUT_FILE}")

    df = preprocess_dataframe(df)

    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    logger.info(f"Saved preprocessed data to: {OUTPUT_FILE}")
    logger.info(f"Final shape: {df.shape}")

    # Show samples
    logger.info("\n--- Sample Preprocessing Results ---")
    samples = df.sample(min(5, len(df)), random_state=42)
    for _, row in samples.iterrows():
        print(f"RAW:   {str(row['text'])[:100]}")
        print(f"CLEAN: {str(row['text_clean'])[:100]}")
        print()


if __name__ == "__main__":
    main()
