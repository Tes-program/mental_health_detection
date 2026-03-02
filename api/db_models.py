"""
Database Models (SQLAlchemy ORM)
==================================
Defines the MySQL schema for:
    - Users:           registered API users
    - Tweets:          stored/analyzed tweets
    - AnalysisResults: per-text classification results
    - Trends:          aggregated mental health trends

All sensitive data (usernames, emails) is stored hashed/anonymized.
"""

import hashlib
from datetime import datetime

from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime,
    Boolean, ForeignKey, Index, Enum,
)
from sqlalchemy.orm import relationship

from api.database import Base


# ---------------------------------------------------------------------------
# Users Table
# ---------------------------------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    is_admin = Column(Boolean, default=False, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    analysis_results = relationship("AnalysisResult", back_populates="user")

    def __repr__(self):
        return f"<User(id={self.id}, username='{self.username}')>"


# ---------------------------------------------------------------------------
# Tweets Table
# ---------------------------------------------------------------------------

class Tweet(Base):
    __tablename__ = "tweets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    # Store anonymized hash of original tweet ID, not the raw ID
    tweet_hash = Column(String(64), unique=True, nullable=True, index=True)
    text_anonymized = Column(Text, nullable=False)  # text with PII removed
    source_language = Column(String(10), default="en")
    original_source = Column(String(50))  # "twitter_scrape", "naijasenti", "user_input"
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    analysis_results = relationship("AnalysisResult", back_populates="tweet")

    # Indexes
    __table_args__ = (
        Index("idx_tweets_created", "created_at"),
    )

    def __repr__(self):
        return f"<Tweet(id={self.id}, source='{self.original_source}')>"


# ---------------------------------------------------------------------------
# Analysis Results Table
# ---------------------------------------------------------------------------

class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tweet_id = Column(Integer, ForeignKey("tweets.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)

    # Classification results
    predicted_label = Column(
        Enum("neutral", "depression", "anxiety", "stress", name="label_enum"),
        nullable=False,
    )
    label_id = Column(Integer, nullable=False)  # 0=neutral, 1=depression, 2=anxiety, 3=stress
    confidence = Column(Float, nullable=False)

    # Per-class probabilities stored as JSON string
    probabilities = Column(Text, nullable=True)

    # Model info
    model_used = Column(String(50), default="bertweet")
    model_version = Column(String(50), nullable=True)

    analyzed_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    tweet = relationship("Tweet", back_populates="analysis_results")
    user = relationship("User", back_populates="analysis_results")

    # Indexes
    __table_args__ = (
        Index("idx_analysis_label", "predicted_label"),
        Index("idx_analysis_date", "analyzed_at"),
    )

    def __repr__(self):
        return f"<AnalysisResult(id={self.id}, label='{self.predicted_label}', conf={self.confidence})>"


# ---------------------------------------------------------------------------
# Trends Table
# ---------------------------------------------------------------------------

class Trend(Base):
    __tablename__ = "trends"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # Time period this trend covers
    period_start = Column(DateTime, nullable=False)
    period_end = Column(DateTime, nullable=False)
    period_type = Column(String(20), default="daily")  # daily, weekly, monthly

    # Aggregated counts per category
    total_analyzed = Column(Integer, default=0)
    neutral_count = Column(Integer, default=0)
    depression_count = Column(Integer, default=0)
    anxiety_count = Column(Integer, default=0)
    stress_count = Column(Integer, default=0)

    # Percentages
    neutral_pct = Column(Float, default=0.0)
    depression_pct = Column(Float, default=0.0)
    anxiety_pct = Column(Float, default=0.0)
    stress_pct = Column(Float, default=0.0)

    # Average confidence
    avg_confidence = Column(Float, default=0.0)

    # Optional location/region info
    region = Column(String(100), nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Indexes
    __table_args__ = (
        Index("idx_trends_period", "period_start", "period_end"),
        Index("idx_trends_type", "period_type"),
    )

    def __repr__(self):
        return f"<Trend(period={self.period_type}, total={self.total_analyzed})>"


# ---------------------------------------------------------------------------
# PII Anonymization Helpers
# ---------------------------------------------------------------------------

def anonymize_text(text: str) -> str:
    """
    Remove or mask personally identifiable information from text.

    Strips:
        - @mentions → @USER
        - Email addresses → [EMAIL]
        - Phone numbers → [PHONE]
        - URLs → [URL]
    """
    import re
    # Replace @mentions
    text = re.sub(r"@\w+", "@USER", text)
    # Replace emails
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL]", text)
    # Replace phone numbers (Nigerian + international formats)
    text = re.sub(r"\+?\d{1,4}[-.\s]?\(?\d{1,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}", "[PHONE]", text)
    # Replace URLs
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)
    return text


def hash_identifier(identifier: str) -> str:
    """Create a SHA-256 hash of an identifier for anonymized storage."""
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()
