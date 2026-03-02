"""
Report Page
============
Summary statistics, recent analyses, and downloadable reports.
"""

import streamlit as st
import pandas as pd
from dashboard import api_client as api

LABEL_META = {
    "neutral":    {"colour": "#2E86AB", "emoji": "😐"},
    "depression": {"colour": "#D32F2F", "emoji": "😔"},
    "anxiety":    {"colour": "#F57C00", "emoji": "😰"},
    "stress":     {"colour": "#7B1FA2", "emoji": "😤"},
}


def render():
    st.header("Analysis Report")

    if not st.session_state.get("token"):
        st.warning("Please login to view reports.")
        return

    # Controls
    col1, col2 = st.columns(2)
    with col1:
        days = st.slider("Report period (days)", 7, 365, 30, step=7)
    with col2:
        limit = st.selectbox("Recent analyses to show", [10, 20, 50, 100], index=1)

    with st.spinner("Generating report …"):
        data = api.get_report(days=days, limit=limit)

    if not data:
        return

    summary = data.get("summary", {})
    recent = data.get("recent_analyses", [])

    total = summary.get("total_analyzed", 0)
    if total == 0:
        st.info("No analyses found for this period. Use the **Analyze** page to classify some texts first.")
        return

    # =========================================================================
    # Summary Cards
    # =========================================================================
    st.subheader("Summary")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Analysed", total)
    c2.metric("Avg Confidence", f"{summary.get('avg_confidence', 0):.1%}")
    most_common = summary.get("most_common_label", "—")
    meta = LABEL_META.get(most_common, {"emoji": "—"})
    c3.metric("Most Common", f"{meta['emoji']} {most_common.title()}")

    # =========================================================================
    # Distribution
    # =========================================================================
    st.subheader("Label Distribution")

    dist = summary.get("label_distribution", {})
    pcts = summary.get("label_percentages", {})

    if dist:
        cols = st.columns(4)
        for i, label in enumerate(["neutral", "depression", "anxiety", "stress"]):
            m = LABEL_META.get(label, LABEL_META["neutral"])
            count = dist.get(label, 0)
            pct = pcts.get(label, 0)
            cols[i].metric(f"{m['emoji']} {label.title()}", f"{count} ({pct:.1f}%)")

        # Chart
        chart_df = pd.DataFrame({
            "Label": [l.title() for l in dist.keys()],
            "Count": list(dist.values()),
        })
        st.bar_chart(chart_df.set_index("Label"), color=["#2E86AB"])

    # =========================================================================
    # Date range
    # =========================================================================
    start = summary.get("date_range_start")
    end = summary.get("date_range_end")
    if start and end:
        st.caption(f"Period: {start[:10]} — {end[:10]}")

    st.divider()

    # =========================================================================
    # Recent Analyses Table
    # =========================================================================
    st.subheader(f"Recent Analyses (last {limit})")

    if recent:
        rows = []
        for r in recent:
            rows.append({
                "Time": r.get("analyzed_at", "")[:19].replace("T", " "),
                "Text": r["text"][:80] + ("…" if len(r["text"]) > 80 else ""),
                "Label": r["predicted_label"].title(),
                "Confidence": f"{r['confidence']:.1%}",
                "Model": r.get("model_used", "—"),
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Download
        full_rows = []
        for r in recent:
            probs = r.get("probabilities", {})
            full_rows.append({
                "analyzed_at": r.get("analyzed_at", ""),
                "text": r["text"],
                "predicted_label": r["predicted_label"],
                "confidence": r["confidence"],
                "neutral_prob": probs.get("neutral", 0),
                "depression_prob": probs.get("depression", 0),
                "anxiety_prob": probs.get("anxiety", 0),
                "stress_prob": probs.get("stress", 0),
                "model_used": r.get("model_used", ""),
            })
        full_df = pd.DataFrame(full_rows)
        csv = full_df.to_csv(index=False)

        st.download_button(
            "Download Full Report (CSV)",
            csv,
            "analysis_report.csv",
            "text/csv",
            use_container_width=True,
        )
    else:
        st.info("No recent analyses found.")
