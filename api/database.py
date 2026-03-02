"""
Database Configuration & Connection
=====================================
SQLAlchemy engine, session factory, and base model for the
mental health detection API.

Uses MySQL via PyMySQL driver. Falls back to SQLite for testing
if MySQL is not available.

Usage:
    from api.database import get_db, engine, Base
"""

import os
import logging
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, declarative_base

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Database URL
# ---------------------------------------------------------------------------

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "mental_health_db")

# Primary: MySQL
MYSQL_URL = (
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    "?charset=utf8mb4"
)

# Fallback: SQLite (for dev/testing without MySQL)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQLITE_URL = f"sqlite:///{PROJECT_ROOT / 'data' / 'mental_health.db'}"


def _get_engine():
    """Try MySQL first, fall back to SQLite."""
    try:
        engine = create_engine(
            MYSQL_URL,
            pool_size=10,
            max_overflow=20,
            pool_recycle=3600,
            echo=False,
        )
        # Test connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info(f"Connected to MySQL: {DB_HOST}:{DB_PORT}/{DB_NAME}")
        return engine
    except Exception as e:
        logger.warning(f"MySQL connection failed: {e}")
        logger.info(f"Falling back to SQLite: {SQLITE_URL}")
        engine = create_engine(SQLITE_URL, echo=False)
        return engine


engine = _get_engine()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


# ---------------------------------------------------------------------------
# Dependency for FastAPI
# ---------------------------------------------------------------------------

def get_db():
    """
    FastAPI dependency that yields a database session.
    Automatically closes the session after the request.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables defined in the models."""
    from api import db_models  # noqa — import to register models
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created/verified.")
