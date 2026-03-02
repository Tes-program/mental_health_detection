"""
Mental Health Detection Dashboard
====================================
Streamlit multi-page app for the Nigerian mental health detection system.

Run:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

# Ensure the project root is on sys.path so "from dashboard …" imports work
# when Streamlit runs this file as a script.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Mental Health Detection — Nigeria",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    /* Label colour badges */
    .label-neutral   { color: #2E86AB; font-weight: 700; }
    .label-depression{ color: #D32F2F; font-weight: 700; }
    .label-anxiety   { color: #F57C00; font-weight: 700; }
    .label-stress    { color: #7B1FA2; font-weight: 700; }
    .confidence-high { color: #2E7D32; }
    .confidence-low  { color: #C62828; }
    /* Sidebar auth section */
    .sidebar-section { margin-bottom: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Imports (after set_page_config)
# ---------------------------------------------------------------------------
from dashboard import api_client as api
from dashboard.pages import overview, analyze, trends, report

# ---------------------------------------------------------------------------
# Session-state defaults
# ---------------------------------------------------------------------------
for key, default in [("token", None), ("username", None), ("is_admin", False)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------------------------------------------------------------------
# Sidebar — Auth + Navigation
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image("https://img.icons8.com/color/96/brain--v2.png", width=64)
    st.title("MH Detection")
    st.caption("Nigerian Social Media")
    st.divider()

    # --- Authentication section ---
    if st.session_state["token"]:
        st.success(f"Logged in as **{st.session_state['username']}**")
        if st.session_state.get("is_admin"):
            st.caption("👑 Admin")
        if st.button("Logout", use_container_width=True):
            api.logout()
            st.rerun()
    else:
        auth_tab = st.radio("Account", ["Login", "Register"], horizontal=True, label_visibility="collapsed")

        if auth_tab == "Login":
            with st.form("login_form"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                if st.form_submit_button("Login", use_container_width=True):
                    if u and p:
                        result = api.login(u, p)
                        if result:
                            st.rerun()
                    else:
                        st.warning("Enter username & password.")
        else:
            with st.form("register_form"):
                u = st.text_input("Username")
                e = st.text_input("Email")
                p = st.text_input("Password", type="password")
                if st.form_submit_button("Register", use_container_width=True):
                    if u and e and p:
                        result = api.register(u, e, p)
                        if result:
                            st.success("Registered! Now login.")
                    else:
                        st.warning("All fields required.")

    st.divider()

    # --- Navigation ---
    page = st.radio(
        "Navigation",
        ["Overview", "Analyze", "Trends", "Report"],
        label_visibility="collapsed",
    )

    # --- API Status ---
    st.divider()
    health = api.health_check()
    if health and health.get("status") == "ok":
        st.caption("🟢 API Online")
    else:
        st.caption("🔴 API Offline")

# ---------------------------------------------------------------------------
# Page Router
# ---------------------------------------------------------------------------

if page == "Overview":
    overview.render()
elif page == "Analyze":
    analyze.render()
elif page == "Trends":
    trends.render()
elif page == "Report":
    report.render()
