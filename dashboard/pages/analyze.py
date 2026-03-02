"""
Analyze Page
==============
Single-text and batch text classification with result visualisation.
"""

import streamlit as st
import pandas as pd
from dashboard import api_client as api


# Colour + emoji map
LABEL_META = {
    "neutral":    {"colour": "#2E86AB", "emoji": "😐", "bg": "#E3F2FD"},
    "depression": {"colour": "#D32F2F", "emoji": "😔", "bg": "#FFEBEE"},
    "anxiety":    {"colour": "#F57C00", "emoji": "😰", "bg": "#FFF3E0"},
    "stress":     {"colour": "#7B1FA2", "emoji": "😤", "bg": "#F3E5F5"},
}

EXAMPLE_TEXTS = [
    "I don tire for this life, wahala too much",
    "My heart dey beat fast fast, I no fit sleep",
    "Abeg make we go chop suya, the weather fine today",
    "Nothing dey make me happy again, everything don spoil",
    "This work load go kill person, no rest at all",
    "E nor easy but we dey push, God dey",
]


def render():
    st.header("Analyze Text")

    if not st.session_state.get("token"):
        st.warning("Please login to use the analysis tools.")
        return

    tab_single, tab_batch = st.tabs(["Single Text", "Batch Analysis"])

    # ==== Single Text ========================================================
    with tab_single:
        st.markdown("Enter Nigerian English, Pidgin, or code-switched text to classify.")

        # Example picker
        example = st.selectbox(
            "Or try an example:",
            ["(type your own)"] + EXAMPLE_TEXTS,
        )
        default = "" if example == "(type your own)" else example

        text = st.text_area(
            "Text to analyse",
            value=default,
            height=120,
            max_chars=1000,
            placeholder="Type or paste text here …",
        )

        if st.button("Analyze", type="primary", use_container_width=True):
            if not text.strip():
                st.warning("Please enter some text.")
            else:
                with st.spinner("Classifying …"):
                    result = api.analyze(text)
                if result:
                    _render_single_result(result)

    # ==== Batch Analysis =====================================================
    with tab_batch:
        st.markdown(
            "Upload a CSV/TXT file **or** paste multiple texts (one per line). "
            "Maximum **50** texts per batch."
        )

        input_method = st.radio(
            "Input method", ["Paste text", "Upload file"], horizontal=True
        )

        texts = []
        if input_method == "Paste text":
            raw = st.text_area(
                "Texts (one per line)",
                height=200,
                placeholder="I don tire for this life\nEverything go be alright\n…",
            )
            if raw.strip():
                texts = [line.strip() for line in raw.strip().splitlines() if line.strip()]
        else:
            uploaded = st.file_uploader("Upload CSV or TXT", type=["csv", "txt"])
            if uploaded:
                if uploaded.name.endswith(".csv"):
                    df = pd.read_csv(uploaded)
                    # Use first text-like column
                    text_col = None
                    for col in df.columns:
                        if df[col].dtype == object:
                            text_col = col
                            break
                    if text_col:
                        texts = df[text_col].dropna().astype(str).tolist()
                        st.info(f"Found **{len(texts)}** texts in column `{text_col}`.")
                    else:
                        st.error("No text column found in CSV.")
                else:
                    content = uploaded.read().decode("utf-8", errors="ignore")
                    texts = [l.strip() for l in content.splitlines() if l.strip()]

        if texts:
            st.caption(f"{len(texts)} text(s) ready")
            if len(texts) > 50:
                st.warning("Only the first 50 texts will be processed.")
                texts = texts[:50]

            if st.button("Analyze Batch", type="primary", use_container_width=True):
                with st.spinner(f"Classifying {len(texts)} texts …"):
                    results = api.analyze_batch(texts)
                if results:
                    _render_batch_results(results)


# ---------------------------------------------------------------------------
# Result renderers
# ---------------------------------------------------------------------------

def _render_single_result(result: dict):
    """Display a rich card for a single classification result."""
    label = result["predicted_label"]
    meta = LABEL_META.get(label, LABEL_META["neutral"])
    confidence = result["confidence"]
    probs = result["probabilities"]

    st.divider()

    # Top result card
    st.markdown(
        f"""
        <div style="background:{meta['bg']}; border-left:5px solid {meta['colour']};
                    border-radius:8px; padding:20px; margin-bottom:16px;">
            <h2 style="margin:0; color:{meta['colour']};">
                {meta['emoji']} {label.title()}
            </h2>
            <p style="font-size:1.1rem; margin:4px 0 0;">
                Confidence: <strong>{confidence:.1%}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Probability breakdown
    st.subheader("Probability Distribution")
    cols = st.columns(4)
    for i, (lbl, prob) in enumerate(probs.items()):
        m = LABEL_META.get(lbl, LABEL_META["neutral"])
        cols[i].metric(f"{m['emoji']} {lbl.title()}", f"{prob:.1%}")

    # Bar chart
    chart_df = pd.DataFrame(
        {"Label": [l.title() for l in probs.keys()], "Probability": list(probs.values())}
    )
    st.bar_chart(chart_df.set_index("Label"), color=["#2E86AB"])

    # Analysed text
    with st.expander("Analysed text (anonymised)"):
        st.code(result.get("text", ""), language=None)


def _render_batch_results(results: list[dict]):
    """Display batch results as a table + summary."""
    st.divider()
    st.subheader(f"Batch Results — {len(results)} texts")

    # Build DataFrame
    rows = []
    for r in results:
        rows.append({
            "Text": r["text"][:80] + ("…" if len(r["text"]) > 80 else ""),
            "Label": r["predicted_label"].title(),
            "Confidence": f"{r['confidence']:.1%}",
            "Neutral": f"{r['probabilities']['neutral']:.3f}",
            "Depression": f"{r['probabilities']['depression']:.3f}",
            "Anxiety": f"{r['probabilities']['anxiety']:.3f}",
            "Stress": f"{r['probabilities']['stress']:.3f}",
        })

    df = pd.DataFrame(rows)

    # Summary metrics
    label_counts = df["Label"].value_counts()
    cols = st.columns(4)
    for i, lbl in enumerate(["Neutral", "Depression", "Anxiety", "Stress"]):
        count = label_counts.get(lbl, 0)
        meta = LABEL_META.get(lbl.lower(), LABEL_META["neutral"])
        cols[i].metric(f"{meta['emoji']} {lbl}", count)

    # Distribution pie
    st.subheader("Label Distribution")
    pie_df = label_counts.reset_index()
    pie_df.columns = ["Label", "Count"]
    st.bar_chart(pie_df.set_index("Label"))

    # Results table
    st.subheader("Detailed Results")
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Download
    csv = df.to_csv(index=False)
    st.download_button(
        "Download as CSV",
        csv,
        "batch_results.csv",
        "text/csv",
        use_container_width=True,
    )
