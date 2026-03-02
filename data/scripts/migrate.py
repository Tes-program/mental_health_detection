"""
Database Migration Utilities
==============================
Lightweight schema migration runner.  Applies numbered SQL files from
``data/schema/`` in order, tracking which have already been applied in
a ``schema_migrations`` table.

Works with both MySQL and SQLite (for local dev).

Usage:
    python -m data.scripts.migrate          # apply pending migrations
    python -m data.scripts.migrate --status # show migration status
"""

import argparse
import logging
from pathlib import Path
from datetime import datetime

from sqlalchemy import text

from api.database import engine

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = PROJECT_ROOT / "data" / "schema"

# ---------------------------------------------------------------------------
# Migration tracking table
# ---------------------------------------------------------------------------

CREATE_MIGRATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    id          INTEGER PRIMARY KEY {autoincrement},
    filename    VARCHAR(255) NOT NULL UNIQUE,
    applied_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    checksum    VARCHAR(64)  DEFAULT NULL
);
"""


def _is_sqlite() -> bool:
    return "sqlite" in str(engine.url)


def _ensure_migrations_table():
    """Create the schema_migrations tracking table if it doesn't exist."""
    auto = "AUTOINCREMENT" if _is_sqlite() else "AUTO_INCREMENT"
    ddl = CREATE_MIGRATIONS_TABLE.format(autoincrement=auto)
    with engine.begin() as conn:
        conn.execute(text(ddl))


def _applied_migrations() -> set[str]:
    """Return set of filenames already applied."""
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT filename FROM schema_migrations")).fetchall()
    return {row[0] for row in rows}


def _available_migrations() -> list[Path]:
    """Return sorted list of *.sql files in the schema directory."""
    if not SCHEMA_DIR.exists():
        return []
    return sorted(SCHEMA_DIR.glob("*.sql"))


# ---------------------------------------------------------------------------
# Apply migrations
# ---------------------------------------------------------------------------

def apply_migrations():
    """Apply all pending SQL migration files in order."""
    _ensure_migrations_table()
    applied = _applied_migrations()
    available = _available_migrations()

    pending = [f for f in available if f.name not in applied]
    if not pending:
        logger.info("All migrations are up-to-date.")
        return

    is_sqlite = _is_sqlite()

    for sql_file in pending:
        logger.info("Applying migration: %s", sql_file.name)
        raw_sql = sql_file.read_text(encoding="utf-8")

        if is_sqlite:
            # SQLite doesn't support most MySQL-specific syntax.
            # Skip raw SQL files and rely on SQLAlchemy ORM instead.
            logger.info("  (SQLite mode — skipping raw SQL, using ORM tables)")
        else:
            # Split on semicolons and run each statement.
            # Handle DELIMITER blocks for stored procedures.
            _execute_mysql_file(raw_sql)

        # Record the migration
        import hashlib
        checksum = hashlib.sha256(raw_sql.encode()).hexdigest()
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO schema_migrations (filename, applied_at, checksum) "
                    "VALUES (:f, :t, :c)"
                ),
                {"f": sql_file.name, "t": datetime.utcnow(), "c": checksum},
            )
        logger.info("  ✓ Applied %s", sql_file.name)

    logger.info("All pending migrations applied (%d total).", len(pending))


def _execute_mysql_file(raw_sql: str):
    """
    Execute a MySQL SQL file that may contain DELIMITER blocks.
    Splits intelligently on DELIMITER directives.
    """
    # Handle custom DELIMITER
    delimiter = ";"
    statements = []
    current = []

    for line in raw_sql.splitlines():
        stripped = line.strip()

        # DELIMITER change
        if stripped.upper().startswith("DELIMITER"):
            parts = stripped.split()
            if len(parts) >= 2:
                # Flush current buffer
                stmt = "\n".join(current).strip()
                if stmt:
                    statements.append(stmt)
                current = []
                delimiter = parts[1]
            continue

        # Check if line ends with current delimiter
        if stripped.endswith(delimiter):
            current.append(line[: line.rfind(delimiter)])
            stmt = "\n".join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []
        else:
            current.append(line)

    # Flush remaining
    stmt = "\n".join(current).strip()
    if stmt:
        statements.append(stmt)

    # Execute each statement
    with engine.begin() as conn:
        for stmt in statements:
            stmt = stmt.strip()
            if not stmt or stmt == delimiter:
                continue
            # Skip USE and CREATE DATABASE for safety
            upper = stmt.upper().lstrip()
            if upper.startswith("USE ") or upper.startswith("CREATE DATABASE"):
                continue
            try:
                conn.execute(text(stmt))
            except Exception as e:
                logger.warning("  Statement failed (may be OK): %s — %s", stmt[:80], e)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def show_status():
    """Print which migrations have been applied."""
    _ensure_migrations_table()
    applied = _applied_migrations()
    available = _available_migrations()

    print(f"\nSchema directory: {SCHEMA_DIR}")
    print(f"Database:         {engine.url}\n")
    print(f"{'File':<30} {'Status':<12}")
    print("-" * 42)

    for f in available:
        status = "✓ applied" if f.name in applied else "○ pending"
        print(f"{f.name:<30} {status:<12}")

    if not available:
        print("  (no migration files found)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Database migration runner")
    parser.add_argument("--status", action="store_true", help="Show migration status")
    args = parser.parse_args()

    if args.status:
        show_status()
    else:
        apply_migrations()
