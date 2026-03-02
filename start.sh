#!/usr/bin/env bash
# =============================================================================
# Deployment Startup Script
# =============================================================================
# Runs all necessary setup and starts both services.
# Used by Railway / Docker / any cloud deployment.
#
# PORT mapping (Railway):
#   - Railway exposes ONE port via $PORT → Streamlit (public)
#   - FastAPI runs on $API_PORT (default 8000) → internal only
#   - Dashboard reaches API via API_BASE=http://localhost:8000
#
# Usage:
#   chmod +x start.sh && ./start.sh
#
# Environment variables:
#   PORT          — Public-facing port for Streamlit (set by Railway)
#   API_PORT      — Internal port for FastAPI (default: 8000)
#   API_BASE      — URL dashboard uses to reach API (default: http://localhost:8000)
#   SEED_ON_BOOT  — If "true", seed demo data on first boot (default: false)
#   SEED_COUNT    — Number of sample texts to seed (default: 100)
# =============================================================================

set -e

echo "============================================"
echo "Mental Health Detection — Starting up ..."
echo "============================================"

# --- 1. Download NLTK data (needed by preprocessing pipeline) ----------------
echo "[1/6] Downloading NLTK data ..."
python -c "
import nltk
for pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet']:
    nltk.download(pkg, quiet=True)
print('NLTK data ready.')
"

# --- 2. Download model from HuggingFace if missing --------------------------
echo "[2/6] Checking model weights ..."
python -m scripts.download_model

# --- 3. Initialise database tables -------------------------------------------
echo "[3/6] Initialising database ..."
python -c "
from api.database import init_db
init_db()
print('Database ready.')
"

# --- 4. Seed demo data (first boot only) ------------------------------------
echo "[4/6] Checking seed data ..."
SEED_ON_BOOT="${SEED_ON_BOOT:-false}"

if [ "$SEED_ON_BOOT" = "true" ]; then
    # Check if DB already has data (skip if already seeded)
    EXISTING=$(python -c "
from api.database import SessionLocal
from api.db_models import AnalysisResult
db = SessionLocal()
count = db.query(AnalysisResult).count()
db.close()
print(count)
" 2>/dev/null || echo "0")

    if [ "$EXISTING" = "0" ] || [ "$EXISTING" = "" ]; then
        echo "  Seeding ${SEED_COUNT:-100} sample texts ..."
        python -m data.scripts.seed_db --count "${SEED_COUNT:-100}" --no-model 2>&1 || echo "  (Seed warning — continuing)"
    else
        echo "  Database already has $EXISTING analysis results — skipping seed."
    fi
else
    echo "  Skipping (set SEED_ON_BOOT=true to enable)."
fi

# --- 5. Run trend aggregation ------------------------------------------------
echo "[5/6] Aggregating trends ..."
python -m data.scripts.aggregate_trends --days 365 2>&1 || echo "  (Aggregation warning — continuing)"

# --- 6. Start services -------------------------------------------------------
echo "[6/6] Starting services ..."

# Ensure API_BASE is set for the dashboard
export API_BASE="${API_BASE:-http://localhost:${API_PORT:-8000}}"
echo "  API_BASE=$API_BASE"

# Start FastAPI in background (internal port, not exposed by Railway)
echo "  Starting API on port ${API_PORT:-8000} (internal) ..."
uvicorn api.main:app \
    --host 0.0.0.0 \
    --port "${API_PORT:-8000}" &

API_PID=$!

# Wait for API to be ready before starting dashboard
echo "  Waiting for API to start ..."
for i in $(seq 1 30); do
    if curl -s "http://localhost:${API_PORT:-8000}/health" > /dev/null 2>&1; then
        echo "  API is ready."
        break
    fi
    sleep 2
done

# Start Streamlit (foreground — Railway keeps the container alive via this)
# Railway's $PORT is the publicly exposed port → Streamlit gets it
echo "  Starting Dashboard on port ${PORT:-8501} (public) ..."
streamlit run dashboard/app.py \
    --server.port "${PORT:-8501}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false

# If Streamlit exits, also kill the API
kill $API_PID 2>/dev/null
