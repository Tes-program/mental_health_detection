"""
Seed Database with Sample Data
================================
Populates the database with:
    1. A default admin user
    2. Sample tweets from the preprocessed dataset
    3. Analysis results for those tweets (using the trained model)

Useful for demos, testing, and initialising a fresh database.

Usage:
    python -m data.scripts.seed_db                # seed everything
    python -m data.scripts.seed_db --admin-only   # only create admin user
    python -m data.scripts.seed_db --count 100    # seed 100 sample texts
"""

import argparse
import json
import logging
import random
from pathlib import Path

import pandas as pd

from api.database import SessionLocal, init_db
from api.db_models import User, Tweet, AnalysisResult, anonymize_text

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELED_FILE = PROJECT_ROOT / "data" / "processed" / "labeled_dataset.csv"

LABEL_NAMES = ["neutral", "depression", "anxiety", "stress"]


# ---------------------------------------------------------------------------
# Admin User
# ---------------------------------------------------------------------------

def seed_admin(db):
    """Create a default admin account if it doesn't exist."""
    import bcrypt

    existing = db.query(User).filter(User.username == "admin").first()
    if existing:
        logger.info("Admin user already exists (id=%d).", existing.id)
        return existing

    hashed = bcrypt.hashpw(b"admin123", bcrypt.gensalt()).decode("utf-8")
    admin = User(
        username="admin",
        email="admin@mentalhealthng.local",
        hashed_password=hashed,
        is_admin=True,
        is_active=True,
    )
    db.add(admin)
    db.commit()
    db.refresh(admin)
    logger.info("Admin user created (id=%d). Default password: admin123", admin.id)
    return admin


# ---------------------------------------------------------------------------
# Sample Texts + Analysis Results
# ---------------------------------------------------------------------------

def seed_sample_data(db, count: int = 200, use_model: bool = True):
    """
    Insert sample tweets and their classification results.

    If *use_model* is True, runs the ML model for predictions.
    Otherwise uses the labels from the labelled dataset directly.
    """
    if not LABELED_FILE.exists():
        logger.warning("Labeled dataset not found at %s — skipping sample data.", LABELED_FILE)
        return

    df = pd.read_csv(LABELED_FILE)
    logger.info("Loaded %d rows from labeled dataset.", len(df))

    # Stratified sample to get a mix of labels
    sample_frames = []
    label_col = "label_id" if "label_id" in df.columns else "label"
    for label_id in range(4):
        if label_col == "label":
            subset = df[df["label"] == LABEL_NAMES[label_id]]
        else:
            subset = df[df["label_id"] == label_id]
        n = min(len(subset), max(count // 4, 5))
        if len(subset) > 0:
            sample_frames.append(subset.sample(n=n, random_state=42))

    sample = pd.concat(sample_frames).sample(frac=1, random_state=42).reset_index(drop=True)
    sample = sample.head(count)
    logger.info("Seeding %d sample texts.", len(sample))

    # Optionally load model for live predictions
    predictor = None
    if use_model:
        try:
            from api.ml_service import MentalHealthPredictor
            predictor = MentalHealthPredictor()
            predictor.load()
            logger.info("Model loaded for seed predictions.")
        except Exception as e:
            logger.warning("Could not load model (%s) — using dataset labels instead.", e)
            predictor = None

    # Get or create admin user for attribution
    admin = db.query(User).filter(User.username == "admin").first()

    inserted = 0
    for _, row in sample.iterrows():
        text_col = row.get("text_clean") or row.get("text") or ""
        if not text_col.strip():
            continue

        anon_text = anonymize_text(str(text_col))

        tweet = Tweet(
            text_anonymized=anon_text,
            original_source="seed_data",
        )
        db.add(tweet)
        db.flush()

        # Predict or use dataset label
        if predictor:
            result = predictor.predict(str(text_col))
            label = result["label"]
            label_id = result["label_id"]
            confidence = result["confidence"]
            probs = result["probabilities"]
        else:
            # Handle both string labels and integer label_ids
            if "label_id" in row.index and pd.notna(row["label_id"]):
                label_id = int(row["label_id"])
                label = LABEL_NAMES[label_id]
            elif "label" in row.index:
                label = str(row["label"])
                label_id = LABEL_NAMES.index(label) if label in LABEL_NAMES else 0
            else:
                label_id = 0
                label = "neutral"
            confidence = round(random.uniform(0.65, 0.99), 4)
            probs = {LABEL_NAMES[i]: (confidence if i == label_id else round((1 - confidence) / 3, 4))
                     for i in range(4)}

        analysis = AnalysisResult(
            tweet_id=tweet.id,
            user_id=admin.id if admin else None,
            predicted_label=label,
            label_id=label_id,
            confidence=confidence,
            probabilities=json.dumps(probs),
            model_used="bertweet" if predictor else "seed_heuristic",
        )
        db.add(analysis)
        inserted += 1

        if inserted % 50 == 0:
            db.commit()
            logger.info("  … %d / %d inserted", inserted, len(sample))

    db.commit()
    logger.info("Seeded %d sample texts + analysis results.", inserted)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Seed the database")
    parser.add_argument("--admin-only", action="store_true", help="Only create admin user")
    parser.add_argument("--count", type=int, default=200, help="Number of sample texts to seed")
    parser.add_argument("--no-model", action="store_true", help="Skip ML model, use dataset labels")
    args = parser.parse_args()

    init_db()
    db = SessionLocal()

    try:
        seed_admin(db)

        if not args.admin_only:
            seed_sample_data(db, count=args.count, use_model=not args.no_model)
    finally:
        db.close()

    logger.info("Database seeding complete.")


if __name__ == "__main__":
    main()
