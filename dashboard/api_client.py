"""
API Client Helper
==================
Thin wrapper around ``requests`` for calling the FastAPI backend.
Manages the base URL and JWT token stored in Streamlit session state.
"""

import os

import streamlit as st
import requests
from typing import Optional


API_BASE = os.getenv("API_BASE", "http://localhost:8000")


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _headers() -> dict:
    """Return Authorization header if a token is stored in session."""
    token = st.session_state.get("token")
    if token:
        return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    return {"Content-Type": "application/json"}


def _handle(resp: requests.Response) -> dict | list | None:
    """Return JSON on success; show error and return None on failure."""
    if resp.status_code in (200, 201):
        return resp.json()
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        detail = resp.text
    st.error(f"API error ({resp.status_code}): {detail}")
    return None


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def register(username: str, email: str, password: str) -> Optional[dict]:
    r = requests.post(
        f"{API_BASE}/auth/register",
        json={"username": username, "email": email, "password": password},
    )
    return _handle(r)


def login(username: str, password: str) -> Optional[dict]:
    r = requests.post(
        f"{API_BASE}/auth/login",
        json={"username": username, "password": password},
    )
    data = _handle(r)
    if data:
        st.session_state["token"] = data["access_token"]
        st.session_state["username"] = data["username"]
        st.session_state["is_admin"] = data.get("is_admin", False)
    return data


def logout():
    for key in ("token", "username", "is_admin"):
        st.session_state.pop(key, None)


def get_me() -> Optional[dict]:
    r = requests.get(f"{API_BASE}/auth/me", headers=_headers())
    return _handle(r)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze(text: str) -> Optional[dict]:
    r = requests.post(f"{API_BASE}/analyze", json={"text": text}, headers=_headers())
    return _handle(r)


def analyze_batch(texts: list[str]) -> Optional[list]:
    payload = [{"text": t} for t in texts]
    r = requests.post(f"{API_BASE}/analyze/batch", json=payload, headers=_headers())
    return _handle(r)


# ---------------------------------------------------------------------------
# Trends & Reports
# ---------------------------------------------------------------------------

def get_trends(period_type: str = "daily", days: int = 30) -> Optional[dict]:
    r = requests.get(
        f"{API_BASE}/trends",
        params={"period_type": period_type, "days": days},
        headers=_headers(),
    )
    return _handle(r)


def get_report(days: int = 30, limit: int = 20) -> Optional[dict]:
    r = requests.get(
        f"{API_BASE}/report",
        params={"days": days, "limit": limit},
        headers=_headers(),
    )
    return _handle(r)


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------

def admin_stats() -> Optional[dict]:
    r = requests.get(f"{API_BASE}/admin/stats", headers=_headers())
    return _handle(r)


def reload_model(model_type: Optional[str] = None) -> Optional[dict]:
    params = {"model_type": model_type} if model_type else {}
    r = requests.post(f"{API_BASE}/admin/reload-model", params=params, headers=_headers())
    return _handle(r)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def health_check() -> Optional[dict]:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.json()
    except Exception:
        return None
