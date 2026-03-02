#!/usr/bin/env bash
# =============================================================================
# Deployment Startup Script
# =============================================================================
# Runs all necessary setup and starts both services.
# Used by Railway / Docker / any cloud deployment.
#
# Usage:
#   chmod +x start.sh && ./start.sh
# =============================================================================

set -e

echo "============================================"
echo "Mental Health Detection — Starting up ..."
echo "============================================"

# --- 1. Download NLTK data (needed by preprocessing pipeline) ----------------
echo "[1/4] Downloading NLTK data ..."
python -c "
import nltk
for pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet']:
    nltk.download(pkg, quiet=True)
print('NLTK data ready.')
"

# --- 2. Download model from HuggingFace if missing --------------------------
echo "[2/4] Checking model weights ..."
python -m scripts.download_model

# --- 3. Initialise database tables -------------------------------------------
echo "[3/4] Initialising database ..."
python -c "
from api.database import init_db
init_db()
print('Database ready.')
"

# --- 4. Start services -------------------------------------------------------
echo "[4/4] Starting services ..."

# Start FastAPI in background
echo "Starting API on port ${API_PORT:-8000} ..."
uvicorn api.main:app \
    --host 0.0.0.0 \
    --port "${API_PORT:-8000}" &

API_PID=$!

# Give the API a moment to start and load the model
sleep 5

# Start Streamlit (foreground — so Railway keeps the container alive)
echo "Starting Dashboard on port ${PORT:-8501} ..."
streamlit run dashboard/app.py \
    --server.port "${PORT:-8501}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false

# If Streamlit exits, also kill the API
kill $API_PID 2>/dev/null
