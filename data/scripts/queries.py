"""
Reusable Database Query Helpers
=================================
Common queries used by API routes, dashboard, and scripts.
Encapsulates SQLAlchemy logic so callers don't need to write raw queries.

Usage:
    from data.scripts.queries import get_label_distribution, search_analyses
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import func, and_, desc
from sqlalchemy.orm import Session

from api.db_models import User, Tweet, AnalysisResult, Trend

logger = logging.getLogger(__name__)

LABEL_NAMES = ["neutral", "depression", "anxiety", "stress"]


# ---------------------------------------------------------------------------
# Analysis Queries
# ---------------------------------------------------------------------------

def get_label_distribution(
    db: Session,
    days: Optional[int] = None,
    user_id: Optional[int] = None,
) -> dict:
    """
    Return label counts and percentages.

    Args:
        db: Database session.
        days: Limit to last N days (None = all time).
        user_id: Filter by specific user (None = all users).

    Returns:
        dict with 'total', 'counts', 'percentages' keys.
    """
    query = db.query(
        AnalysisResult.predicted_label,
        func.count(AnalysisResult.id).label("cnt"),
    )

    if days:
        cutoff = datetime.utcnow() - timedelta(days=days)
        query = query.filter(AnalysisResult.analyzed_at >= cutoff)
    if user_id:
        query = query.filter(AnalysisResult.user_id == user_id)

    query = query.group_by(AnalysisResult.predicted_label)
    rows = query.all()

    counts = {label: 0 for label in LABEL_NAMES}
    for label, cnt in rows:
        counts[label] = cnt

    total = sum(counts.values())
    pcts = {k: round(v / total * 100, 2) if total else 0 for k, v in counts.items()}

    return {"total": total, "counts": counts, "percentages": pcts}


def get_confidence_stats(
    db: Session,
    days: Optional[int] = None,
) -> dict:
    """Return average, min, and max confidence scores."""
    query = db.query(
        func.avg(AnalysisResult.confidence),
        func.min(AnalysisResult.confidence),
        func.max(AnalysisResult.confidence),
        func.count(AnalysisResult.id),
    )
    if days:
        cutoff = datetime.utcnow() - timedelta(days=days)
        query = query.filter(AnalysisResult.analyzed_at >= cutoff)

    avg_c, min_c, max_c, total = query.one()
    return {
        "avg_confidence": round(float(avg_c or 0), 4),
        "min_confidence": round(float(min_c or 0), 4),
        "max_confidence": round(float(max_c or 0), 4),
        "total": total,
    }


def get_recent_analyses(
    db: Session,
    limit: int = 20,
    user_id: Optional[int] = None,
    label: Optional[str] = None,
) -> list[AnalysisResult]:
    """Return the most recent analysis results with tweet text."""
    query = db.query(AnalysisResult).join(Tweet)

    if user_id:
        query = query.filter(AnalysisResult.user_id == user_id)
    if label:
        query = query.filter(AnalysisResult.predicted_label == label)

    return (
        query
        .order_by(desc(AnalysisResult.analyzed_at))
        .limit(limit)
        .all()
    )


def search_analyses(
    db: Session,
    keyword: str,
    limit: int = 50,
) -> list[AnalysisResult]:
    """Search analysed texts by keyword (case-insensitive LIKE)."""
    pattern = f"%{keyword}%"
    return (
        db.query(AnalysisResult)
        .join(Tweet)
        .filter(Tweet.text_anonymized.ilike(pattern))
        .order_by(desc(AnalysisResult.analyzed_at))
        .limit(limit)
        .all()
    )


def get_analyses_by_date_range(
    db: Session,
    start: datetime,
    end: datetime,
    label: Optional[str] = None,
) -> list[AnalysisResult]:
    """Return analyses within a date range, optionally filtered by label."""
    query = db.query(AnalysisResult).filter(
        and_(
            AnalysisResult.analyzed_at >= start,
            AnalysisResult.analyzed_at <= end,
        )
    )
    if label:
        query = query.filter(AnalysisResult.predicted_label == label)

    return query.order_by(AnalysisResult.analyzed_at).all()


# ---------------------------------------------------------------------------
# User Queries
# ---------------------------------------------------------------------------

def get_user_stats(db: Session, user_id: int) -> dict:
    """Return per-user analysis statistics."""
    total = (
        db.query(func.count(AnalysisResult.id))
        .filter(AnalysisResult.user_id == user_id)
        .scalar()
    )
    avg_conf = (
        db.query(func.avg(AnalysisResult.confidence))
        .filter(AnalysisResult.user_id == user_id)
        .scalar()
    )
    last = (
        db.query(func.max(AnalysisResult.analyzed_at))
        .filter(AnalysisResult.user_id == user_id)
        .scalar()
    )
    dist = get_label_distribution(db, user_id=user_id)

    return {
        "user_id": user_id,
        "total_analyses": total or 0,
        "avg_confidence": round(float(avg_conf or 0), 4),
        "last_analysis": last,
        "label_distribution": dist,
    }


def get_top_users(db: Session, limit: int = 10) -> list[dict]:
    """Return users with the most analyses."""
    rows = (
        db.query(
            User.id,
            User.username,
            func.count(AnalysisResult.id).label("cnt"),
        )
        .join(AnalysisResult, AnalysisResult.user_id == User.id)
        .group_by(User.id, User.username)
        .order_by(desc("cnt"))
        .limit(limit)
        .all()
    )
    return [{"user_id": r[0], "username": r[1], "analyses": r[2]} for r in rows]


# ---------------------------------------------------------------------------
# Trend Queries
# ---------------------------------------------------------------------------

def get_daily_counts(
    db: Session,
    days: int = 30,
) -> list[dict]:
    """
    Return daily analysis counts grouped by label.
    Computed from raw analysis_results (not the trends table).
    """
    cutoff = datetime.utcnow() - timedelta(days=days)

    rows = (
        db.query(
            func.date(AnalysisResult.analyzed_at).label("day"),
            AnalysisResult.predicted_label,
            func.count(AnalysisResult.id).label("cnt"),
        )
        .filter(AnalysisResult.analyzed_at >= cutoff)
        .group_by("day", AnalysisResult.predicted_label)
        .order_by("day")
        .all()
    )

    # Pivot into per-day dicts
    from collections import defaultdict
    by_day = defaultdict(lambda: {"neutral": 0, "depression": 0, "anxiety": 0, "stress": 0})
    for day, label, cnt in rows:
        by_day[str(day)][label] = cnt

    return [{"date": day, **counts} for day, counts in sorted(by_day.items())]


def get_hourly_pattern(db: Session, days: int = 7) -> list[dict]:
    """
    Return analysis counts grouped by hour of day (0–23).
    Useful for identifying peak usage times.
    """
    cutoff = datetime.utcnow() - timedelta(days=days)

    rows = (
        db.query(
            func.extract("hour", AnalysisResult.analyzed_at).label("hour"),
            func.count(AnalysisResult.id).label("cnt"),
        )
        .filter(AnalysisResult.analyzed_at >= cutoff)
        .group_by("hour")
        .order_by("hour")
        .all()
    )

    return [{"hour": int(h), "count": cnt} for h, cnt in rows]


# ---------------------------------------------------------------------------
# System Queries
# ---------------------------------------------------------------------------

def get_system_overview(db: Session) -> dict:
    """Return high-level system metrics."""
    return {
        "total_users": db.query(func.count(User.id)).scalar() or 0,
        "active_users": db.query(func.count(User.id)).filter(User.is_active == True).scalar() or 0,
        "total_tweets": db.query(func.count(Tweet.id)).scalar() or 0,
        "total_analyses": db.query(func.count(AnalysisResult.id)).scalar() or 0,
        "total_trends": db.query(func.count(Trend.id)).scalar() or 0,
    }
