"""
FastAPI Main Application
=========================
Entry point for the Mental Health Detection API.

Run:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.database import init_db
from api.routes import (
    auth_router,
    analysis_router,
    trends_router,
    report_router,
    admin_router,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: initialise DB tables, pre-load the ML model.
    Shutdown: (no special cleanup needed for now).
    """
    logger.info("Starting Mental Health Detection API …")

    # 1. Create / verify DB tables
    init_db()

    # 2. Pre-load the ML model so the first request is fast
    from api.ml_service import get_predictor
    try:
        predictor = get_predictor()
        logger.info("ML model loaded: %s", predictor.get_model_info())
    except Exception as e:
        logger.error("Failed to load ML model on startup: %s", e)
        logger.warning("The API will start, but /analyze will fail until the model is available.")

    yield  # ← application runs here

    logger.info("Shutting down Mental Health Detection API …")


# ---------------------------------------------------------------------------
# App Factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Mental Health Detection API",
    description=(
        "AI-powered mental health detection system tailored for Nigerian "
        "social media content. Detects depression, anxiety, and stress "
        "from Nigerian English, Pidgin, and code-switched text."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# CORS — allow Streamlit dashboard & local dev
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",   # Streamlit default
        "http://localhost:3000",   # React (if used)
        "http://127.0.0.1:8501",
        "http://127.0.0.1:3000",
        "*",                       # Allow all in dev — tighten in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Register Routers
# ---------------------------------------------------------------------------

app.include_router(auth_router)
app.include_router(analysis_router)
app.include_router(trends_router)
app.include_router(report_router)
app.include_router(admin_router)


# ---------------------------------------------------------------------------
# Root / Health-check
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    """Health-check endpoint."""
    return {
        "status": "ok",
        "service": "Mental Health Detection API",
        "version": "1.0.0",
    }


@app.get("/health", tags=["Health"])
def health():
    """Detailed health-check with model status."""
    try:
        from api.ml_service import get_predictor
        predictor = get_predictor()
        model_info = predictor.get_model_info()
    except Exception:
        model_info = {"status": "unavailable"}

    return {
        "status": "ok",
        "model": model_info,
    }
