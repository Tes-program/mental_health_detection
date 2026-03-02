"""
Trend Aggregation Job
=======================
Computes daily / weekly / monthly trend snapshots from ``analysis_results``
and upserts them into the ``trends`` table.

Can be run as:
    - A one-off script:    python -m data.scripts.aggregate_trends
    - A scheduled cron:    */30 * * * * cd /path && venv/bin/python -m data.scripts.aggregate_trends
    - Called from Python:  from data.scripts.aggregate_trends import aggregate_all

Usage:
    python -m data.scripts.aggregate_trends                 # all periods
    python -m data.scripts.aggregate_trends --period daily  # daily only
    python -m data.scripts.aggregate_trends --days 90       # last 90 days
"""

import argparse
import logging
from datetime import datetime, timedelta
from collections import defaultdict

from sqlalchemy import func, and_
from sqlalchemy.orm import Session

from api.database import SessionLocal, init_db
from api.db_models import AnalysisResult, Trend

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")

LABEL_NAMES = ["neutral", "depression", "anxiety", "stress"]


# ---------------------------------------------------------------------------
# Core Aggregation
# ---------------------------------------------------------------------------

def _bucket_key(dt: datetime, period_type: str) -> datetime:
    """Return the start of the bucket a datetime falls into."""
    if period_type == "daily":
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)
    elif period_type == "weekly":
        # Monday-aligned ISO week
        start = dt - timedelta(days=dt.weekday())
        return start.replace(hour=0, minute=0, second=0, microsecond=0)
    elif period_type == "monthly":
        return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    else:
        raise ValueError(f"Unknown period_type: {period_type}")


def _bucket_end(start: datetime, period_type: str) -> datetime:
    """Return the end of the bucket given a start datetime."""
    if period_type == "daily":
        return start + timedelta(days=1)
    elif period_type == "weekly":
        return start + timedelta(days=7)
    elif period_type == "monthly":
        # Next month, 1st day
        if start.month == 12:
            return start.replace(year=start.year + 1, month=1)
        return start.replace(month=start.month + 1)
    else:
        raise ValueError(f"Unknown period_type: {period_type}")


def aggregate(db: Session, period_type: str = "daily", days: int = 30) -> int:
    """
    Aggregate analysis results into trend rows for the given period type.

    Returns the number of trend rows upserted.
    """
    cutoff = datetime.utcnow() - timedelta(days=days)
    logger.info("Aggregating '%s' trends for the last %d days …", period_type, days)

    # Fetch raw results
    results = (
        db.query(AnalysisResult)
        .filter(AnalysisResult.analyzed_at >= cutoff)
        .order_by(AnalysisResult.analyzed_at)
        .all()
    )

    if not results:
        logger.info("No analysis results found in the last %d days.", days)
        return 0

    # Group into buckets
    buckets: dict[datetime, list[AnalysisResult]] = defaultdict(list)
    for r in results:
        key = _bucket_key(r.analyzed_at, period_type)
        buckets[key].append(r)

    upserted = 0
    for start, items in sorted(buckets.items()):
        end = _bucket_end(start, period_type)
        total = len(items)
        counts = {label: 0 for label in LABEL_NAMES}
        conf_sum = 0.0

        for item in items:
            counts[item.predicted_label] += 1
            conf_sum += item.confidence

        # Check if trend row already exists
        existing = (
            db.query(Trend)
            .filter(
                and_(
                    Trend.period_start == start,
                    Trend.period_end == end,
                    Trend.period_type == period_type,
                )
            )
            .first()
        )

        if existing:
            # Update in place
            existing.total_analyzed = total
            existing.neutral_count = counts["neutral"]
            existing.depression_count = counts["depression"]
            existing.anxiety_count = counts["anxiety"]
            existing.stress_count = counts["stress"]
            existing.neutral_pct = round(counts["neutral"] / total * 100, 2)
            existing.depression_pct = round(counts["depression"] / total * 100, 2)
            existing.anxiety_pct = round(counts["anxiety"] / total * 100, 2)
            existing.stress_pct = round(counts["stress"] / total * 100, 2)
            existing.avg_confidence = round(conf_sum / total, 4)
        else:
            # Insert new
            trend = Trend(
                period_start=start,
                period_end=end,
                period_type=period_type,
                total_analyzed=total,
                neutral_count=counts["neutral"],
                depression_count=counts["depression"],
                anxiety_count=counts["anxiety"],
                stress_count=counts["stress"],
                neutral_pct=round(counts["neutral"] / total * 100, 2),
                depression_pct=round(counts["depression"] / total * 100, 2),
                anxiety_pct=round(counts["anxiety"] / total * 100, 2),
                stress_pct=round(counts["stress"] / total * 100, 2),
                avg_confidence=round(conf_sum / total, 4),
            )
            db.add(trend)

        upserted += 1

    db.commit()
    logger.info("Upserted %d '%s' trend rows.", upserted, period_type)
    return upserted


def aggregate_all(days: int = 30):
    """Run aggregation for all period types."""
    init_db()
    db = SessionLocal()
    total = 0
    try:
        for period in ("daily", "weekly", "monthly"):
            total += aggregate(db, period_type=period, days=days)
    finally:
        db.close()

    logger.info("Trend aggregation complete — %d total rows upserted.", total)
    return total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate mental health trends")
    parser.add_argument(
        "--period",
        choices=["daily", "weekly", "monthly", "all"],
        default="all",
        help="Period type to aggregate (default: all)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Look-back window in days (default: 30)",
    )
    args = parser.parse_args()

    if args.period == "all":
        aggregate_all(days=args.days)
    else:
        init_db()
        db = SessionLocal()
        try:
            aggregate(db, period_type=args.period, days=args.days)
        finally:
            db.close()
