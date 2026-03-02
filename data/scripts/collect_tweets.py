"""
Twitter/X Data Collection Script for Nigerian Mental Health Detection
=====================================================================
Uses Tweepy with the official X API v2 to collect tweets containing
Nigerian mental health keywords in English, Pidgin, and local slang.

Requirements:
    pip install tweepy pandas python-dotenv

.env file needs:
    TWITTER_BEARER_TOKEN=your_bearer_token_here

Usage:
    python -m data.scripts.collect_tweets

Cost-saving changes vs previous version:
    - Phrases grouped into 7 OR-queries (one per category) instead of 88
      individual queries — reduces API calls by ~92%
    - max_results capped at 30 per query instead of 100
    - start_time includes a 10-minute safety buffer to avoid time-drift
      errors from the X API
"""

import os
import time
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import tweepy
import pandas as pd
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = RAW_DATA_DIR / "tweets_raw.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Nigerian Mental Health Keywords
# ---------------------------------------------------------------------------

KEYWORDS = {
    "depression_english": [
        "I feel depressed",
        "I'm so depressed",
        "feeling hopeless",
        "I want to die",
        "suicide",
        "I can't go on",
        "I feel empty inside",
        "life is meaningless",
        "I feel worthless",
        "nothing makes me happy",
        "I hate my life",
        "depression Nigeria",
    ],
    "depression_pidgin": [
        "I don tire for this life",
        "I wan kpai",
        "life no get meaning",
        "I no wan wake up again",
        "everything don spoil",
        "I just dey exist",
        "I no fit do again",
        "wetin be the point",
        "I don give up",
        "make I just die",
        "I no see reason to live",
        "my heart dey pain me",
        "I dey feel empty",
        "nothing dey make me happy",
        "I no dey alright",
        "I get problem for my mind",
        "thinking don kill me",
        "something don do me",
    ],
    "anxiety_english": [
        "I can't stop worrying",
        "anxiety is killing me",
        "panic attack",
        "I feel anxious",
        "I'm losing my mind",
        "my heart keeps racing",
        "I feel restless",
        "anxiety Nigeria",
        "I can't breathe properly",
        "overthinking everything",
    ],
    "anxiety_pidgin": [
        "my heart dey race",
        "I no fit sleep",
        "wahala too much",
        "fear dey catch me",
        "I dey shake",
        "I dey fear tomorrow",
        "my mind no dey rest",
        "I dey think too much",
        "anxiety dey worry me",
        "I no fit breathe well",
        "e be like say I go craze",
    ],
    "stress_english": [
        "I'm so stressed",
        "too much pressure",
        "I'm overwhelmed",
        "I can't cope anymore",
        "burnout",
        "I'm breaking down",
        "stress is killing me",
        "I need a break",
        "mental health Nigeria",
    ],
    "stress_pidgin": [
        "stress dey kill me",
        "my head dey pain me",
        "I don tire",
        "pressure too much",
        "this country don finish me",
        "wahala no dey end",
        "body no be firewood",
        "I no fit carry this load again",
        "this life no balance",
        "hustle don tear me",
        "naija stress go kill person",
        "e don do me",
        "omo this life no balance",
        "omo I don tire",
        "this wahala go finish me",
    ],
    "general_nigerian": [
        "mental health awareness Nigeria",
        "therapy Lagos",
        "therapy Abuja",
        "see therapist Nigeria",
        "emotional pain",
        "nobody understands me",
        "I dey battle am alone",
        "God abeg help me",
        "I no fit pretend again",
        "smile dey outside, pain dey inside",
        "I dey carry am alone",
        "NYSC wahala",
        "university stress",
    ],
}

# X API v2 has a hard limit on query length (1024 chars).
# We chunk phrases within each category to stay safely under this.
MAX_QUERY_CHARS = 900  # conservative buffer below the 1024 hard limit


# ---------------------------------------------------------------------------
# Query Builder
# ---------------------------------------------------------------------------

def build_category_queries() -> list[tuple[str, str]]:
    """
    Build a list of (query_string, category) tuples.

    Each category's phrases are grouped into OR-queries for efficiency.
    If a category has too many phrases to fit in one query (>900 chars),
    it is automatically split into chunks.

    Returns:
        List of (query_string, category) tuples ready for the API.
    """
    all_queries = []

    for category, phrases in KEYWORDS.items():
        chunks = []
        current_chunk = []
        current_len = 0

        for phrase in phrases:
            # Format: "phrase" — with quotes for exact match
            formatted = f'"{phrase}"'
            # +4 accounts for ' OR ' separator between phrases
            addition = len(formatted) + (4 if current_chunk else 0)

            if current_len + addition > MAX_QUERY_CHARS and current_chunk:
                # Flush current chunk
                chunks.append(current_chunk)
                current_chunk = [formatted]
                current_len = len(formatted)
            else:
                current_chunk.append(formatted)
                current_len += addition

        if current_chunk:
            chunks.append(current_chunk)

        for i, chunk in enumerate(chunks):
            or_query = " OR ".join(chunk)
            full_query = f"({or_query}) -is:retweet"
            # Label multi-chunk categories clearly in logs
            label = category if len(chunks) == 1 else f"{category}_part{i+1}"
            all_queries.append((full_query, label))

    return all_queries


# ---------------------------------------------------------------------------
# Tweet Processing
# ---------------------------------------------------------------------------

def tweet_to_dict(
    tweet: tweepy.Tweet,
    user: tweepy.User | None,
    query: str,
    category: str,
) -> dict:
    """Flatten a Tweepy v2 Tweet object into a flat dictionary."""
    metrics = tweet.public_metrics or {}
    return {
        "tweet_id": str(tweet.id),
        "created_at": tweet.created_at.isoformat() if tweet.created_at else None,
        "text": tweet.text,
        "lang": tweet.lang,
        "author_id": str(tweet.author_id),
        "username": user.username if user else None,
        "user_location": user.location if user else None,
        "retweet_count": metrics.get("retweet_count", 0),
        "like_count": metrics.get("like_count", 0),
        "reply_count": metrics.get("reply_count", 0),
        "quote_count": metrics.get("quote_count", 0),
        "keyword_query": query,
        "category": category,
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }


def save_tweets(tweets_data: list[dict]) -> int:
    """
    Append new tweets to CSV, deduplicating on tweet_id.
    Returns the total number of unique tweets in the file.
    """
    if not tweets_data:
        return 0

    new_df = pd.DataFrame(tweets_data)

    if OUTPUT_FILE.exists():
        existing_df = pd.read_csv(OUTPUT_FILE, dtype={"tweet_id": str})
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined.drop_duplicates(subset="tweet_id", keep="first", inplace=True)
    else:
        combined = new_df

    combined.to_csv(OUTPUT_FILE, index=False)
    return len(combined)


# ---------------------------------------------------------------------------
# Client Setup
# ---------------------------------------------------------------------------

def setup_client() -> tweepy.Client:
    """Initialize Tweepy client with Bearer Token from .env."""
    bearer_token = os.getenv("TWITTER_BEARER_TOKEN")
    if not bearer_token:
        raise EnvironmentError(
            "TWITTER_BEARER_TOKEN not found in .env file.\n"
            "Get it from: https://developer.twitter.com/en/portal/dashboard"
        )
    return tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=True)


# ---------------------------------------------------------------------------
# Main Collection
# ---------------------------------------------------------------------------

def collect_tweets(
    client: tweepy.Client,
    max_results_per_query: int = 30,
    days_back: int = 7,
) -> None:
    """
    Search tweets for all keyword queries and save results incrementally.

    Args:
        client: Authenticated Tweepy v2 client.
        max_results_per_query: Tweets per query. Min 10, max 100.
                               Keep low (10–30) to manage API credit usage.
        days_back: How far back to search. Max 7 on Basic tier.
    """
    # Safety buffer: stay 10 minutes inside the 7-day window to avoid
    # start_time drift errors as the script runs over time
    start_time = (
        datetime.now(timezone.utc)
        - timedelta(days=days_back)
        + timedelta(minutes=10)
    )

    queries = build_category_queries()
    max_results_per_query = max(10, min(max_results_per_query, 100))  # clamp to API limits

    logger.info(f"Total queries to run: {len(queries)}")
    logger.info(f"Max results per query: {max_results_per_query}")
    logger.info(f"Searching from: {start_time.strftime('%Y-%m-%d %H:%M UTC')}")
    logger.info("-" * 60)

    total_collected = 0
    total_unique = 0

    for i, (query, category) in enumerate(queries, 1):
        logger.info(f"[{i}/{len(queries)}] [{category}]")
        logger.info(f"  Query: {query[:120]}{'...' if len(query) > 120 else ''}")

        try:
            response = client.search_recent_tweets(
                query=query,
                max_results=max_results_per_query,
                start_time=start_time,
                tweet_fields=["created_at", "lang", "public_metrics", "author_id"],
                user_fields=["username", "location"],
                expansions=["author_id"],
            )
        except tweepy.TooManyRequests:
            logger.warning("  Rate limit hit — waiting for Tweepy to retry...")
            continue
        except tweepy.TwitterServerError as e:
            logger.warning(f"  Twitter server error: {e}. Skipping.")
            continue
        except tweepy.BadRequest as e:
            logger.error(f"  Bad request: {e}. Skipping.")
            continue
        except Exception as e:
            logger.error(f"  Unexpected error: {e}. Skipping.")
            continue

        if not response.data:
            logger.info("  → No tweets found.")
            continue

        # Build user lookup from expanded includes
        users = {}
        if response.includes and "users" in response.includes:
            users = {str(u.id): u for u in response.includes["users"]}

        tweets_data = [
            tweet_to_dict(tweet, users.get(str(tweet.author_id)), query, category)
            for tweet in response.data
        ]

        total_collected += len(tweets_data)
        total_unique = save_tweets(tweets_data)

        logger.info(
            f"  → Collected {len(tweets_data)} | "
            f"Running total: {total_collected} | "
            f"Unique saved: {total_unique}"
        )

        # 1 second between requests to respect Basic tier rate limits
        time.sleep(1)

    logger.info("=" * 60)
    logger.info("Collection complete.")
    logger.info(f"  Total collected (with duplicates): {total_collected}")
    logger.info(f"  Total unique tweets saved:         {total_unique}")
    logger.info(f"  Output file: {OUTPUT_FILE}")


def main():
    logger.info("=" * 60)
    logger.info("Nigerian Mental Health Tweet Collector (Tweepy v2)")
    logger.info("=" * 60)

    client = setup_client()
    collect_tweets(
        client,
        max_results_per_query=30,  # ~$0.15 per query at this setting
        days_back=7,               # max 7 on Basic tier; 30 on Pro
    )


if __name__ == "__main__":
    main()