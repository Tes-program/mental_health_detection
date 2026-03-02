"""
Pydantic Schemas (Request/Response Models)
============================================
Defines all request bodies and response shapes for the API.
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, EmailStr


# ---------------------------------------------------------------------------
# Auth Schemas
# ---------------------------------------------------------------------------

class UserRegister(BaseModel):
    username: str = Field(..., min_length=3, max_length=100, examples=["teslim"])
    email: str = Field(..., examples=["user@example.com"])
    password: str = Field(..., min_length=6, examples=["securepass123"])


class UserLogin(BaseModel):
    username: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    is_admin: bool


class UserOut(BaseModel):
    id: int
    username: str
    email: str
    is_admin: bool
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


# ---------------------------------------------------------------------------
# Analysis Schemas
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    """Request body for POST /analyze."""
    text: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        examples=["I don tire for this life, wahala too much"],
    )


class ProbabilityScores(BaseModel):
    neutral: float
    depression: float
    anxiety: float
    stress: float


class AnalyzeResponse(BaseModel):
    """Response from POST /analyze."""
    text: str
    predicted_label: str
    label_id: int
    confidence: float
    probabilities: ProbabilityScores
    model_used: str
    analyzed_at: datetime


# ---------------------------------------------------------------------------
# Trends Schemas
# ---------------------------------------------------------------------------

class TrendItem(BaseModel):
    period_start: datetime
    period_end: datetime
    period_type: str
    total_analyzed: int
    neutral_count: int
    depression_count: int
    anxiety_count: int
    stress_count: int
    neutral_pct: float
    depression_pct: float
    anxiety_pct: float
    stress_pct: float
    avg_confidence: float

    class Config:
        from_attributes = True


class TrendsResponse(BaseModel):
    total_records: int
    trends: list[TrendItem]


# ---------------------------------------------------------------------------
# Report Schemas
# ---------------------------------------------------------------------------

class ReportSummary(BaseModel):
    total_analyzed: int
    label_distribution: dict[str, int]
    label_percentages: dict[str, float]
    avg_confidence: float
    most_common_label: str
    date_range_start: Optional[datetime] = None
    date_range_end: Optional[datetime] = None


class ReportResponse(BaseModel):
    summary: ReportSummary
    recent_analyses: list[AnalyzeResponse]


# ---------------------------------------------------------------------------
# Admin Schemas
# ---------------------------------------------------------------------------

class RetrainRequest(BaseModel):
    """Request body for POST /update-model."""
    epochs: int = Field(default=3, ge=1, le=20)
    batch_size: int = Field(default=16, ge=4, le=64)
    learning_rate: float = Field(default=2e-5, gt=0, lt=1)


class RetrainResponse(BaseModel):
    status: str
    message: str
    model_version: Optional[str] = None
