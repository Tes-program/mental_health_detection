"""
Overview Page
==============
System health, quick stats, and model information.
"""

import streamlit as st
from dashboard import api_client as api


# Label colour map used across pages
LABEL_COLOURS = {
    "neutral": "#2E86AB",
    "depression": "#D32F2F",
    "anxiety": "#F57C00",
    "stress": "#7B1FA2",
}


def render():
    st.header("System Overview")
    st.markdown(
        "AI-powered mental health detection for **Nigerian social media content** — "
        "detecting depression, anxiety, and stress from Nigerian English, Pidgin, and "
        "code-switched text."
    )

    # ---- Health check -------------------------------------------------------
    health = api.health_check()

    col1, col2, col3 = st.columns(3)

    if health and health.get("status") == "ok":
        model_info = health.get("model", {})
        col1.metric("API Status", "Online ✅")
        col2.metric("Model", model_info.get("model_type", "—").title())
        col3.metric("Device", model_info.get("device", "—").upper())
    else:
        col1.metric("API Status", "Offline ❌")
        col2.metric("Model", "—")
        col3.metric("Device", "—")
        st.warning(
            "The API backend is not reachable. Make sure it is running:\n\n"
            "```bash\nuvicorn api.main:app --host 0.0.0.0 --port 8000\n```"
        )
        return

    st.divider()

    # ---- Quick stats (requires auth) ----------------------------------------
    if not st.session_state.get("token"):
        st.info("Login to see detailed statistics and use the analysis tools.")
        _show_about()
        return

    # Try admin stats first; fall back to report summary
    if st.session_state.get("is_admin"):
        stats = api.admin_stats()
        if stats:
            st.subheader("System Statistics")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Users", stats.get("total_users", 0))
            c2.metric("Total Analyses", stats.get("total_analyses", 0))
            c3.metric("Total Texts Stored", stats.get("total_tweets", 0))

    # Report summary
    report = api.get_report(days=30, limit=5)
    if report:
        summary = report.get("summary", {})
        total = summary.get("total_analyzed", 0)

        st.subheader("Last 30 Days")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Texts Analyzed", total)
        m2.metric("Avg Confidence", f"{summary.get('avg_confidence', 0):.1%}")
        m3.metric("Most Common", summary.get("most_common_label", "—").title())
        m4.metric("Date Range", "30 days")

        # Distribution bar
        dist = summary.get("label_percentages", {})
        if dist:
            st.subheader("Label Distribution")
            for label, pct in dist.items():
                colour = LABEL_COLOURS.get(label, "#888")
                st.markdown(
                    f"**{label.title()}** — {pct:.1f}%"
                )
                st.progress(pct / 100)

    _show_about()


def _show_about():
    """Render the 'About' expander."""
    st.divider()
    with st.expander("About this system", expanded=False):
        st.markdown("""
        ### Mental Health Detection System

        This system uses a fine-tuned **BERTweet** transformer model to classify
        Nigerian social media text into four categories:

        | Label | Description |
        |-------|------------|
        | **Neutral** | No mental health concern detected |
        | **Depression** | Indicators of depressive sentiment |
        | **Anxiety** | Signs of anxious thoughts or worry |
        | **Stress** | Expressions of stress or burnout |

        **Training data:** ~9,400 texts from Nigerian Twitter and the AfriSenti
        NaijaSenti corpus, preprocessed with Pidgin normalisation, emoji-to-text
        conversion, and code-switch handling.

        **Model performance:** 97.5% accuracy, 0.854 macro F1 on the held-out
        test set.
        """)
