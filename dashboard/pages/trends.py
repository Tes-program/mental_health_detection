"""
Trends Page
============
Interactive visualizations of mental health classification trends
using Plotly for rich, presentation-ready charts.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dashboard import api_client as api


LABEL_COLOURS = {
    "Neutral": "#2E86AB",
    "Depression": "#D32F2F",
    "Anxiety": "#F57C00",
    "Stress": "#7B1FA2",
}

LABEL_ORDER = ["Neutral", "Depression", "Anxiety", "Stress"]


def render():
    st.header("📊 Mental Health Trends")

    if not st.session_state.get("token"):
        st.warning("Please login to view trends.")
        return

    # Controls
    col1, col2 = st.columns(2)
    with col1:
        period = st.selectbox("Period", ["daily", "weekly", "monthly"], index=0)
    with col2:
        days = st.slider("Look-back (days)", min_value=7, max_value=365, value=30, step=7)

    with st.spinner("Loading trends …"):
        data = api.get_trends(period_type=period, days=days)

    if not data or data.get("total_records", 0) == 0:
        st.info(
            "No trend data yet. Analyse some texts first using the **Analyze** page, "
            "then come back here to see trends over time."
        )
        return

    trends = data["trends"]
    df = pd.DataFrame(trends)

    # Parse dates
    df["period_start"] = pd.to_datetime(df["period_start"])
    df = df.sort_values("period_start")
    df["period_label"] = df["period_start"].dt.strftime("%b %d, %Y")

    # ---- Top-level KPI metrics ----------------------------------------------
    latest = df.iloc[-1]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Periods", len(df))
    m2.metric("Total Analyzed", int(latest["total_analyzed"]))
    m3.metric("Avg Confidence", f"{latest['avg_confidence']:.1%}")
    # Dominant label this period
    label_counts = {
        "Neutral": int(latest["neutral_count"]),
        "Depression": int(latest["depression_count"]),
        "Anxiety": int(latest["anxiety_count"]),
        "Stress": int(latest["stress_count"]),
    }
    dominant = max(label_counts, key=label_counts.get)
    m4.metric("Dominant Label", dominant)
    m5.metric("Its Count", label_counts[dominant])

    st.divider()

    # ---- 1. Donut Chart — Current Period Breakdown --------------------------
    st.subheader("Current Period Breakdown")

    col_donut, col_bars = st.columns([1, 1])

    with col_donut:
        donut_labels = list(label_counts.keys())
        donut_values = list(label_counts.values())
        donut_colors = [LABEL_COLOURS[l] for l in donut_labels]

        fig_donut = go.Figure(data=[go.Pie(
            labels=donut_labels,
            values=donut_values,
            hole=0.55,
            marker=dict(colors=donut_colors, line=dict(color="#fff", width=2)),
            textinfo="label+percent",
            textfont=dict(size=13),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        )])
        fig_donut.update_layout(
            showlegend=False,
            height=350,
            margin=dict(t=20, b=20, l=20, r=20),
            annotations=[dict(
                text=f"<b>{int(latest['total_analyzed'])}</b><br>total",
                x=0.5, y=0.5, font_size=18, showarrow=False,
            )],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_bars:
        # Horizontal bar chart for counts — great for single-period data
        bar_df = pd.DataFrame({
            "Label": donut_labels,
            "Count": donut_values,
            "Percentage": [
                latest["neutral_pct"], latest["depression_pct"],
                latest["anxiety_pct"], latest["stress_pct"],
            ],
        })
        bar_df = bar_df.sort_values("Count", ascending=True)

        fig_hbar = go.Figure()
        fig_hbar.add_trace(go.Bar(
            y=bar_df["Label"],
            x=bar_df["Count"],
            orientation="h",
            marker_color=[LABEL_COLOURS[l] for l in bar_df["Label"]],
            text=[f'{c}  ({p:.1f}%)' for c, p in zip(bar_df["Count"], bar_df["Percentage"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Count: %{x}<extra></extra>",
        ))
        fig_hbar.update_layout(
            height=350,
            margin=dict(t=20, b=20, l=20, r=40),
            xaxis=dict(title="Count", showgrid=True, gridcolor="#f0f0f0"),
            yaxis=dict(title=""),
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_hbar, use_container_width=True)

    st.divider()

    # ---- 2. Stacked Area / Line — Counts Over Time -------------------------
    st.subheader("Classification Trends Over Time")

    # Reshape for plotly
    count_cols = {
        "neutral_count": "Neutral",
        "depression_count": "Depression",
        "anxiety_count": "Anxiety",
        "stress_count": "Stress",
    }
    melted_counts = df.melt(
        id_vars=["period_start", "period_label"],
        value_vars=list(count_cols.keys()),
        var_name="category",
        value_name="count",
    )
    melted_counts["category"] = melted_counts["category"].map(count_cols)

    if len(df) > 1:
        # Multiple periods — use area chart for trend visualization
        fig_trend = px.area(
            melted_counts,
            x="period_start",
            y="count",
            color="category",
            color_discrete_map=LABEL_COLOURS,
            category_orders={"category": LABEL_ORDER},
            labels={"count": "Count", "period_start": "Period", "category": "Label"},
            hover_data={"period_label": True, "period_start": False},
        )
        fig_trend.update_traces(
            mode="lines+markers",
            line=dict(width=2),
            marker=dict(size=8),
            hovertemplate="<b>%{customdata[0]}</b><br>Count: %{y}<extra>%{fullData.name}</extra>",
        )
    else:
        # Single period — use grouped bar chart (much better than dots)
        fig_trend = px.bar(
            melted_counts,
            x="category",
            y="count",
            color="category",
            color_discrete_map=LABEL_COLOURS,
            category_orders={"category": LABEL_ORDER},
            labels={"count": "Count", "category": "Label"},
            text="count",
        )
        fig_trend.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>",
        )

    fig_trend.update_layout(
        height=420,
        margin=dict(t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0", title="Count"),
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    # ---- 3. Percentage Distribution — Stacked Bar ---------------------------
    st.subheader("Percentage Distribution")

    pct_cols = {
        "neutral_pct": "Neutral",
        "depression_pct": "Depression",
        "anxiety_pct": "Anxiety",
        "stress_pct": "Stress",
    }
    melted_pct = df.melt(
        id_vars=["period_start", "period_label"],
        value_vars=list(pct_cols.keys()),
        var_name="category",
        value_name="percentage",
    )
    melted_pct["category"] = melted_pct["category"].map(pct_cols)

    fig_pct = px.bar(
        melted_pct,
        x="period_label" if len(df) <= 12 else "period_start",
        y="percentage",
        color="category",
        color_discrete_map=LABEL_COLOURS,
        category_orders={"category": LABEL_ORDER},
        labels={"percentage": "Percentage (%)", "category": "Label",
                "period_label": "Period", "period_start": "Period"},
        text=melted_pct["percentage"].apply(lambda v: f"{v:.1f}%"),
        barmode="stack",
    )
    fig_pct.update_traces(
        textposition="inside",
        textfont=dict(color="white", size=11),
        hovertemplate="<b>%{fullData.name}</b><br>%{y:.1f}%<extra></extra>",
    )
    fig_pct.update_layout(
        height=420,
        margin=dict(t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(title="Percentage (%)", showgrid=True, gridcolor="#f0f0f0",
                   range=[0, 105]),
        xaxis=dict(title=""),
    )
    st.plotly_chart(fig_pct, use_container_width=True)

    st.divider()

    # ---- 4. Confidence Gauge + Volume ---------------------------------------
    st.subheader("Model Confidence & Volume")

    col_gauge, col_vol = st.columns([1, 1])

    with col_gauge:
        avg_conf = float(latest["avg_confidence"])
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=avg_conf * 100,
            number=dict(suffix="%", font=dict(size=36)),
            title=dict(text="Avg Confidence (Latest Period)", font=dict(size=14)),
            gauge=dict(
                axis=dict(range=[0, 100], ticksuffix="%"),
                bar=dict(color="#4CAF50"),
                bgcolor="white",
                steps=[
                    dict(range=[0, 50], color="#ffebee"),
                    dict(range=[50, 75], color="#fff3e0"),
                    dict(range=[75, 100], color="#e8f5e9"),
                ],
                threshold=dict(line=dict(color="#D32F2F", width=3), thickness=0.8, value=60),
            ),
        ))
        fig_gauge.update_layout(
            height=300,
            margin=dict(t=60, b=20, l=30, r=30),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_vol:
        if len(df) > 1:
            fig_vol = px.bar(
                df,
                x="period_label" if len(df) <= 12 else "period_start",
                y="total_analyzed",
                labels={"total_analyzed": "Texts Analyzed",
                        "period_label": "Period", "period_start": "Period"},
                text="total_analyzed",
                color_discrete_sequence=["#2E86AB"],
            )
            fig_vol.update_traces(
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Analyzed: %{y}<extra></extra>",
            )
        else:
            # Single period — show a big number card instead
            fig_vol = go.Figure(go.Indicator(
                mode="number+delta",
                value=int(latest["total_analyzed"]),
                title=dict(text="Texts Analyzed (This Period)", font=dict(size=14)),
                number=dict(font=dict(size=48, color="#2E86AB")),
            ))

        fig_vol.update_layout(
            height=300,
            margin=dict(t=60, b=20, l=30, r=30),
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(showgrid=True, gridcolor="#f0f0f0") if len(df) > 1 else {},
            xaxis=dict(showgrid=False) if len(df) > 1 else {},
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    # ---- 5. Raw data expander -----------------------------------------------
    with st.expander("📋 Raw trend data"):
        display_cols = [
            "period_label", "total_analyzed",
            "neutral_count", "depression_count", "anxiety_count", "stress_count",
            "neutral_pct", "depression_pct", "anxiety_pct", "stress_pct",
            "avg_confidence",
        ]
        available = [c for c in display_cols if c in df.columns]
        st.dataframe(
            df[available].rename(columns={"period_label": "Period"}),
            use_container_width=True,
            hide_index=True,
        )

        csv = df.to_csv(index=False)
        st.download_button("⬇ Download CSV", csv, "trends_data.csv", "text/csv")
