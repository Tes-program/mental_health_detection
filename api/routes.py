"""
API Routes
===========
FastAPI routers for:
    - /auth   — registration & login
    - /analyze — mental health text classification
    - /trends  — aggregated trend data
    - /report  — summary report
    - /admin   — model management (admin-only)
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from sqlalchemy import func

from api.database import get_db
from api.db_models import User, Tweet, AnalysisResult, Trend, anonymize_text
from api.auth import (
    authenticate_user,
    create_access_token,
    create_user,
    get_current_user,
    get_admin_user,
)
from api.schemas import (
    UserRegister,
    UserLogin,
    Token,
    UserOut,
    AnalyzeRequest,
    AnalyzeResponse,
    ProbabilityScores,
    TrendItem,
    TrendsResponse,
    ReportSummary,
    ReportResponse,
    RetrainRequest,
    RetrainResponse,
)
from api.ml_service import get_predictor, reload_predictor

logger = logging.getLogger(__name__)


# ===========================================================================
# Auth Router
# ===========================================================================

auth_router = APIRouter(prefix="/auth", tags=["Authentication"])


@auth_router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(body: UserRegister, db: Session = Depends(get_db)):
    """Register a new user account."""
    user = create_user(
        db=db,
        username=body.username,
        email=body.email,
        password=body.password,
    )
    return user


@auth_router.post("/login", response_model=Token)
def login(body: UserLogin, db: Session = Depends(get_db)):
    """Authenticate and return a JWT access token."""
    user = authenticate_user(db, body.username, body.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(data={"sub": user.username})
    return Token(
        access_token=access_token,
        token_type="bearer",
        username=user.username,
        is_admin=user.is_admin,
    )


@auth_router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)):
    """Return the current authenticated user's profile."""
    return current_user


# ===========================================================================
# Analysis Router
# ===========================================================================

analysis_router = APIRouter(prefix="/analyze", tags=["Analysis"])


@analysis_router.post("", response_model=AnalyzeResponse)
def analyze_text(
    body: AnalyzeRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Classify a text for mental health indicators.

    Returns predicted label (neutral / depression / anxiety / stress),
    confidence score, and per-class probability distribution.
    """
    predictor = get_predictor()
    result = predictor.predict(body.text)

    # Store anonymized text + result in DB
    anon_text = anonymize_text(body.text)

    tweet = Tweet(
        text_anonymized=anon_text,
        original_source="user_input",
    )
    db.add(tweet)
    db.flush()  # get tweet.id

    analysis = AnalysisResult(
        tweet_id=tweet.id,
        user_id=current_user.id,
        predicted_label=result["label"],
        label_id=result["label_id"],
        confidence=result["confidence"],
        probabilities=json.dumps(result["probabilities"]),
        model_used=predictor.model_type or "bertweet",
    )
    db.add(analysis)
    db.commit()
    db.refresh(analysis)

    return AnalyzeResponse(
        text=anon_text,
        predicted_label=result["label"],
        label_id=result["label_id"],
        confidence=result["confidence"],
        probabilities=ProbabilityScores(**result["probabilities"]),
        model_used=predictor.model_type or "bertweet",
        analyzed_at=analysis.analyzed_at,
    )


@analysis_router.post("/batch", response_model=list[AnalyzeResponse])
def analyze_batch(
    texts: list[AnalyzeRequest],
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Classify multiple texts in one request (max 50).
    """
    if len(texts) > 50:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 50 texts per batch request.",
        )

    predictor = get_predictor()
    responses = []

    for item in texts:
        result = predictor.predict(item.text)
        anon_text = anonymize_text(item.text)

        tweet = Tweet(text_anonymized=anon_text, original_source="user_input")
        db.add(tweet)
        db.flush()

        analysis = AnalysisResult(
            tweet_id=tweet.id,
            user_id=current_user.id,
            predicted_label=result["label"],
            label_id=result["label_id"],
            confidence=result["confidence"],
            probabilities=json.dumps(result["probabilities"]),
            model_used=predictor.model_type or "bertweet",
        )
        db.add(analysis)
        db.flush()
        db.refresh(analysis)

        responses.append(AnalyzeResponse(
            text=anon_text,
            predicted_label=result["label"],
            label_id=result["label_id"],
            confidence=result["confidence"],
            probabilities=ProbabilityScores(**result["probabilities"]),
            model_used=predictor.model_type or "bertweet",
            analyzed_at=analysis.analyzed_at,
        ))

    db.commit()
    return responses


# ===========================================================================
# Trends Router
# ===========================================================================

trends_router = APIRouter(prefix="/trends", tags=["Trends"])


@trends_router.get("", response_model=TrendsResponse)
def get_trends(
    period_type: str = Query("daily", description="daily | weekly | monthly"),
    days: int = Query(30, ge=1, le=365, description="Look-back window in days"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Return aggregated mental health trends for the given period.

    If pre-computed trend rows exist, return those.
    Otherwise compute on-the-fly from analysis_results.
    """
    cutoff = datetime.utcnow() - timedelta(days=days)

    # Try pre-computed trends first
    trends = (
        db.query(Trend)
        .filter(
            Trend.period_type == period_type,
            Trend.period_start >= cutoff,
        )
        .order_by(Trend.period_start.desc())
        .all()
    )

    if trends:
        return TrendsResponse(
            total_records=len(trends),
            trends=[TrendItem.model_validate(t) for t in trends],
        )

    # ----- Compute on-the-fly from analysis_results -----
    computed = _compute_trends(db, period_type, cutoff)
    return TrendsResponse(total_records=len(computed), trends=computed)


def _compute_trends(
    db: Session, period_type: str, cutoff: datetime
) -> list[TrendItem]:
    """Compute trend buckets from raw analysis results."""
    results = (
        db.query(AnalysisResult)
        .filter(AnalysisResult.analyzed_at >= cutoff)
        .order_by(AnalysisResult.analyzed_at)
        .all()
    )

    if not results:
        return []

    # Determine bucket size
    if period_type == "weekly":
        bucket_days = 7
    elif period_type == "monthly":
        bucket_days = 30
    else:
        bucket_days = 1

    buckets: dict[str, list[AnalysisResult]] = {}
    for r in results:
        # Bucket key = start-of-period date string
        day_offset = (r.analyzed_at - cutoff).days
        bucket_idx = day_offset // bucket_days
        bucket_start = cutoff + timedelta(days=bucket_idx * bucket_days)
        key = bucket_start.strftime("%Y-%m-%d")
        buckets.setdefault(key, []).append(r)

    trend_items = []
    for key, items in sorted(buckets.items()):
        start = datetime.strptime(key, "%Y-%m-%d")
        end = start + timedelta(days=bucket_days)
        total = len(items)
        counts = {"neutral": 0, "depression": 0, "anxiety": 0, "stress": 0}
        conf_sum = 0.0
        for item in items:
            counts[item.predicted_label] += 1
            conf_sum += item.confidence

        trend_items.append(TrendItem(
            period_start=start,
            period_end=end,
            period_type=period_type,
            total_analyzed=total,
            neutral_count=counts["neutral"],
            depression_count=counts["depression"],
            anxiety_count=counts["anxiety"],
            stress_count=counts["stress"],
            neutral_pct=round(counts["neutral"] / total * 100, 2) if total else 0,
            depression_pct=round(counts["depression"] / total * 100, 2) if total else 0,
            anxiety_pct=round(counts["anxiety"] / total * 100, 2) if total else 0,
            stress_pct=round(counts["stress"] / total * 100, 2) if total else 0,
            avg_confidence=round(conf_sum / total, 4) if total else 0,
        ))

    return trend_items


# ===========================================================================
# Report Router
# ===========================================================================

report_router = APIRouter(prefix="/report", tags=["Report"])


@report_router.get("", response_model=ReportResponse)
def get_report(
    days: int = Query(30, ge=1, le=365, description="Look-back window in days"),
    limit: int = Query(20, ge=1, le=100, description="Number of recent analyses"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Return a summary report of recent mental health analyses.
    """
    cutoff = datetime.utcnow() - timedelta(days=days)

    # Aggregate stats
    rows = (
        db.query(AnalysisResult)
        .filter(AnalysisResult.analyzed_at >= cutoff)
        .all()
    )

    total = len(rows)
    if total == 0:
        return ReportResponse(
            summary=ReportSummary(
                total_analyzed=0,
                label_distribution={},
                label_percentages={},
                avg_confidence=0.0,
                most_common_label="N/A",
            ),
            recent_analyses=[],
        )

    dist = {"neutral": 0, "depression": 0, "anxiety": 0, "stress": 0}
    conf_sum = 0.0
    for r in rows:
        dist[r.predicted_label] += 1
        conf_sum += r.confidence

    pcts = {k: round(v / total * 100, 2) for k, v in dist.items()}
    most_common = max(dist, key=dist.get)

    # Recent analyses (with tweet text)
    recent = (
        db.query(AnalysisResult)
        .join(Tweet)
        .filter(AnalysisResult.analyzed_at >= cutoff)
        .order_by(AnalysisResult.analyzed_at.desc())
        .limit(limit)
        .all()
    )

    recent_items = []
    for r in recent:
        probs_dict = json.loads(r.probabilities) if r.probabilities else {}
        recent_items.append(AnalyzeResponse(
            text=r.tweet.text_anonymized if r.tweet else "",
            predicted_label=r.predicted_label,
            label_id=r.label_id,
            confidence=r.confidence,
            probabilities=ProbabilityScores(**probs_dict) if probs_dict else ProbabilityScores(
                neutral=0, depression=0, anxiety=0, stress=0
            ),
            model_used=r.model_used or "bertweet",
            analyzed_at=r.analyzed_at,
        ))

    return ReportResponse(
        summary=ReportSummary(
            total_analyzed=total,
            label_distribution=dist,
            label_percentages=pcts,
            avg_confidence=round(conf_sum / total, 4),
            most_common_label=most_common,
            date_range_start=cutoff,
            date_range_end=datetime.utcnow(),
        ),
        recent_analyses=recent_items,
    )


# ===========================================================================
# Admin Router
# ===========================================================================

admin_router = APIRouter(prefix="/admin", tags=["Admin"])


@admin_router.post("/retrain", response_model=RetrainResponse)
def retrain_model(
    body: RetrainRequest,
    admin_user: User = Depends(get_admin_user),
):
    """
    Trigger model retraining (admin-only).

    NOTE: In production this should be an async background task.
    Here we provide the endpoint scaffold; full retraining logic
    can be wired in when needed.
    """
    logger.info(
        "Model retrain triggered by admin '%s' — epochs=%d, batch=%d, lr=%s",
        admin_user.username,
        body.epochs,
        body.batch_size,
        body.learning_rate,
    )

    # Placeholder — actual retraining can call models/train_bertweet.py logic
    return RetrainResponse(
        status="accepted",
        message=(
            f"Retraining queued with epochs={body.epochs}, "
            f"batch_size={body.batch_size}, lr={body.learning_rate}. "
            "This is a placeholder — connect to a task queue for production use."
        ),
    )


@admin_router.post("/reload-model", response_model=dict)
def reload_model(
    model_type: Optional[str] = Query(None, description="bertweet or naive_bayes"),
    admin_user: User = Depends(get_admin_user),
):
    """
    Hot-reload the ML model without restarting the server (admin-only).
    """
    predictor = reload_predictor(model_type=model_type)
    info = predictor.get_model_info()
    logger.info("Model reloaded by admin '%s': %s", admin_user.username, info)
    return {"status": "ok", "model_info": info}


@admin_router.get("/stats", response_model=dict)
def admin_stats(
    admin_user: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Return high-level system statistics (admin-only)."""
    total_users = db.query(func.count(User.id)).scalar()
    total_analyses = db.query(func.count(AnalysisResult.id)).scalar()
    total_tweets = db.query(func.count(Tweet.id)).scalar()

    predictor = get_predictor()

    return {
        "total_users": total_users,
        "total_analyses": total_analyses,
        "total_tweets": total_tweets,
        "model_info": predictor.get_model_info(),
    }
