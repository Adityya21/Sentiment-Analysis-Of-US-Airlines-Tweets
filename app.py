"""
US Airline Tweet Sentiment Dashboard
=====================================
An intermediate-level NLP & data analysis project that goes beyond
pre-labelled sentiment.  It applies VADER sentiment scoring in real
time, engineers text features, and uses advanced visualisations to
uncover patterns in how travellers talk about US airlines.

Author : Aditya Yashovardhan
Stack  : Streamlit · Pandas · Plotly · VADER · Matplotlib · WordCloud
"""

from dataclasses import dataclass
from typing import Optional
import re
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud, STOPWORDS


# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class DashboardConfig:
    """Centralised settings for the dashboard."""
    dataset_path: str = "Tweets.csv"
    page_title: str = "Airline Tweet Sentiment · Dashboard"
    page_icon: str = "🛫"
    max_wordcloud_words: int = 200
    map_sample_cap: int = 600
    search_result_cap: int = 250
    plotly_template: str = "plotly_white"


CFG = DashboardConfig()

# Curated colour palettes
SENTIMENT_COLORS: dict[str, str] = {
    "positive": "#10b981",
    "neutral":  "#6366f1",
    "negative": "#ef4444",
}

AIRLINE_COLORS: list[str] = [
    "#0ea5e9", "#8b5cf6", "#f59e0b",
    "#ec4899", "#14b8a6", "#f97316",
]

ALL_MODULES: list[str] = [
    "📊 Sentiment Overview",
    "🧪 VADER vs Labels",
    "🏢 Airline Comparison",
    "🔬 Text Features",
    "⚠️ Negative Reasons",
    "☁️ Word Clouds",
    "🗺️ Geo & Time",
    "🔎 Tweet Search",
]


# ═══════════════════════════════════════════════════════════════════════
#  DATA LOADING & FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════

@st.cache_resource
def get_vader_analyzer() -> SentimentIntensityAnalyzer:
    """Lazily initialise VADER once and cache it."""
    return SentimentIntensityAnalyzer()


@st.cache_data(show_spinner="Loading & engineering features …")
def load_and_prepare(path: str) -> pd.DataFrame:
    """
    Read the CSV, validate columns, parse dates, and engineer
    a rich set of text-level features.
    """
    required = {"airline_sentiment", "airline", "text", "tweet_created"}
    df = pd.read_csv(path)
    missing = required - set(df.columns)
    if missing:
        st.error(f"Dataset missing columns: {missing}")
        st.stop()

    # ── datetime features ─────────────────────────────────────────
    df["tweet_created"] = pd.to_datetime(df["tweet_created"], errors="coerce")
    df["hour"]    = df["tweet_created"].dt.hour
    df["weekday"] = df["tweet_created"].dt.day_name()

    # ── text features ─────────────────────────────────────────────
    df["char_count"]    = df["text"].str.len()
    df["word_count"]    = df["text"].str.split().str.len()
    df["mention_count"] = df["text"].apply(
        lambda t: len(re.findall(r"@\w+", str(t)))
    )
    df["hashtag_count"] = df["text"].apply(
        lambda t: len(re.findall(r"#\w+", str(t)))
    )
    df["has_url"] = df["text"].str.contains(
        r"https?://", case=False, na=False
    ).astype(int)

    # ── VADER live scoring ────────────────────────────────────────
    vader = get_vader_analyzer()
    scores = df["text"].apply(lambda t: vader.polarity_scores(str(t)))
    df["vader_compound"] = scores.apply(lambda s: s["compound"])
    df["vader_pos"]      = scores.apply(lambda s: s["pos"])
    df["vader_neu"]      = scores.apply(lambda s: s["neu"])
    df["vader_neg"]      = scores.apply(lambda s: s["neg"])
    df["vader_label"]    = df["vader_compound"].apply(_vader_label)

    return df


def _vader_label(compound: float) -> str:
    """Map VADER compound score to a sentiment label."""
    if compound >= 0.05:
        return "positive"
    elif compound <= -0.05:
        return "negative"
    return "neutral"


# ── helper utilities ──────────────────────────────────────────────────

def sentiment_stats(df: pd.DataFrame, col: str = "airline_sentiment") -> pd.DataFrame:
    """Value-count a sentiment column into a tidy frame."""
    s = df[col].value_counts().reset_index()
    s.columns = ["sentiment", "count"]
    return s


def airline_sentiment_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Crosstab of airline × sentiment normalised to row %."""
    ct = pd.crosstab(df["airline"], df["airline_sentiment"], normalize="index")
    ct = ct.reset_index()
    ct.columns.name = None
    return ct


def parse_coordinates(subset: pd.DataFrame) -> pd.DataFrame:
    """Extract lat/lon from the tweet_coord string column."""
    if "tweet_coord" not in subset.columns:
        return pd.DataFrame(columns=["lat", "lon"])
    tmp = subset.copy()
    tmp["tweet_coord"] = tmp["tweet_coord"].astype(str)
    tmp = tmp[tmp["tweet_coord"].str.startswith("[")]
    parts = tmp["tweet_coord"].str.strip("[]").str.split(",", expand=True)
    if parts.shape[1] < 2:
        return pd.DataFrame(columns=["lat", "lon"])
    tmp["lat"] = pd.to_numeric(parts[0], errors="coerce")
    tmp["lon"] = pd.to_numeric(parts[1], errors="coerce")
    tmp = tmp.dropna(subset=["lat", "lon"])
    tmp = tmp[(tmp["lat"] != 0) | (tmp["lon"] != 0)]
    return tmp[["lat", "lon"]]


def build_wordcloud(corpus: str) -> plt.Figure:
    """Generate a styled word-cloud figure."""
    stops = STOPWORDS | {"https", "http", "co", "RT", "amp", "t", "re", "will"}
    cleaned = " ".join(
        w for w in corpus.split()
        if not w.startswith("@") and not w.startswith("http")
    )
    wc = WordCloud(
        stopwords=stops,
        background_color="#0f172a",
        colormap="cool",
        width=960,
        height=500,
        max_words=CFG.max_wordcloud_words,
    ).generate(cleaned or "empty")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  PAGE SETUP & CUSTOM CSS
# ═══════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title=CFG.page_title,
    page_icon=CFG.page_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── KPI cards ────────────────────────────────────────────── */
.kpi {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
    border: 1px solid rgba(129,140,248,0.2);
    border-radius: 16px;
    padding: 24px 16px;
    text-align: center;
    color: #e2e8f0;
    box-shadow: 0 8px 32px rgba(0,0,0,0.25);
    transition: transform 0.2s;
}
.kpi:hover { transform: translateY(-3px); }
.kpi .val { font-size: 2rem; font-weight: 700; color: #a5b4fc; margin: 0; }
.kpi .lbl { font-size: 0.82rem; opacity: 0.7; margin: 6px 0 0; }

/* ── tabs ─────────────────────────────────────────────────── */
div[data-testid="stTabs"] button { font-size: 1rem !important; }

/* ── agreement badge ──────────────────────────────────────── */
.badge-agree { color: #10b981; font-weight: 600; }
.badge-disagree { color: #ef4444; font-weight: 600; }

/* ── empty state ──────────────────────────────────────────── */
.empty-state {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    border: 1px solid rgba(129,140,248,0.15);
    border-radius: 20px;
    padding: 64px 40px;
    text-align: center;
    color: #94a3b8;
    box-shadow: 0 8px 40px rgba(0,0,0,0.35);
    margin: 40px auto;
    max-width: 700px;
}
.empty-state .icon { font-size: 3.5rem; margin-bottom: 16px; }
.empty-state h2 {
    color: #c7d2fe;
    font-size: 1.6rem;
    font-weight: 700;
    margin: 0 0 12px;
}
.empty-state p {
    font-size: 1rem;
    line-height: 1.7;
    color: #94a3b8;
    margin: 0;
}
.empty-state .hint {
    display: inline-block;
    margin-top: 24px;
    padding: 10px 22px;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 30px;
    font-size: 0.85rem;
    color: #a5b4fc;
}

/* ── validation banner ────────────────────────────────────── */
.val-error {
    background: rgba(239,68,68,0.1);
    border-left: 4px solid #ef4444;
    border-radius: 8px;
    padding: 10px 14px;
    color: #fca5a5;
    font-size: 0.88rem;
    margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("🛫 US Airline Tweet Sentiment Dashboard")
st.caption(
    "An intermediate NLP project combining **pre-labelled sentiment** with "
    "**live VADER scoring**, text feature engineering, and advanced "
    "visualisations — built on ~15 000 tweets from the Kaggle Twitter "
    "US Airline Sentiment dataset."
)

# ═══════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════════════════════════

tweet_df = load_and_prepare(CFG.dataset_path)
all_airlines = sorted(tweet_df["airline"].unique())

# ═══════════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALISATION
# ═══════════════════════════════════════════════════════════════════════

if "submitted" not in st.session_state:
    st.session_state.submitted = False
if "pick_airlines" not in st.session_state:
    st.session_state.pick_airlines = []
if "pick_sentiments" not in st.session_state:
    st.session_state.pick_sentiments = []
if "pick_modules" not in st.session_state:
    st.session_state.pick_modules = []

# ═══════════════════════════════════════════════════════════════════════
#  SIDEBAR — CONFIGURATION FORM
# ═══════════════════════════════════════════════════════════════════════

st.sidebar.header("🎛️ Configure Analysis")
st.sidebar.caption("Select your filters and click **Generate Analysis** to begin.")

with st.sidebar.form("filter_form", clear_on_submit=False):
    st.markdown("#### ✈️ Airlines")
    pick_airlines = st.multiselect(
        "Select one or more airlines",
        all_airlines,
        default=[],
        help="Narrow every visualisation to specific carriers.",
        placeholder="Choose airlines…",
    )

    st.markdown("#### 💬 Sentiments")
    pick_sentiments = st.multiselect(
        "Select one or more sentiments",
        ["positive", "neutral", "negative"],
        default=[],
        placeholder="Choose sentiments…",
    )

    st.markdown("#### 📂 Analysis Modules")
    pick_modules = st.multiselect(
        "Select modules to generate",
        ALL_MODULES,
        default=[],
        help="Choose which analyses to run. Leave empty to generate all.",
        placeholder="All modules (default)…",
    )

    st.markdown("")
    submitted = st.form_submit_button(
        "🔍 Generate Analysis",
        use_container_width=True,
        type="primary",
    )

# ── Validate and commit to session state ──────────────────────────────

if submitted:
    errors = []
    if not pick_airlines:
        errors.append("Please select at least one **airline**.")
    if not pick_sentiments:
        errors.append("Please select at least one **sentiment**.")

    if errors:
        for err in errors:
            st.sidebar.markdown(
                f'<div class="val-error">⚠️ {err}</div>',
                unsafe_allow_html=True,
            )
        st.session_state.submitted = False
    else:
        st.session_state.submitted = True
        st.session_state.pick_airlines   = pick_airlines
        st.session_state.pick_sentiments = pick_sentiments
        # Empty module list = run all
        st.session_state.pick_modules = pick_modules if pick_modules else ALL_MODULES

# ═══════════════════════════════════════════════════════════════════════
#  EMPTY STATE — shown before any submission
# ═══════════════════════════════════════════════════════════════════════

if not st.session_state.submitted:
    st.markdown(
        """
        <div class="empty-state">
            <div class="icon">📊</div>
            <h2>No Analysis Generated Yet</h2>
            <p>
                Configure the filters and analysis options in the sidebar,
                then click <strong>Generate Analysis</strong> to view insights.
            </p>
            <span class="hint">← Start by selecting Airlines &amp; Sentiments in the sidebar</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ═══════════════════════════════════════════════════════════════════════
#  EVERYTHING BELOW ONLY RUNS AFTER SUBMISSION
# ═══════════════════════════════════════════════════════════════════════

active_airlines   = st.session_state.pick_airlines
active_sentiments = st.session_state.pick_sentiments
active_modules    = st.session_state.pick_modules

filtered = tweet_df[
    tweet_df["airline"].isin(active_airlines)
    & tweet_df["airline_sentiment"].isin(active_sentiments)
]

# ── Active filter summary in sidebar ──────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.markdown("**📌 Active Filters**")
st.sidebar.markdown(
    f"Airlines: `{'`, `'.join(active_airlines)}`\n\n"
    f"Sentiments: `{'`, `'.join(active_sentiments)}`"
)
st.sidebar.caption(f"Showing **{len(filtered):,}** tweets")

# ── Random Tweet widget ────────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.subheader("💬 Random Tweet")
rnd_sent = st.sidebar.selectbox("Sentiment", active_sentiments)
pool = filtered[filtered["airline_sentiment"] == rnd_sent]
if not pool.empty:
    sample_row = pool.sample(1).iloc[0]
    st.sidebar.info(sample_row["text"])
    vader_c = sample_row["vader_compound"]
    st.sidebar.caption(
        f"VADER compound: **{vader_c:+.3f}** → "
        f"{'🟢' if vader_c>=0.05 else '🔴' if vader_c<=-0.05 else '🟡'}"
    )
else:
    st.sidebar.warning("No tweets match current filters.")

st.sidebar.markdown("---")
st.sidebar.download_button(
    "⬇️  Download filtered data (CSV)",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="filtered_tweets.csv",
    mime="text/csv",
)

# ═══════════════════════════════════════════════════════════════════════
#  GENERATE ANALYSIS (with loading spinner)
# ═══════════════════════════════════════════════════════════════════════

with st.spinner("Generating analysis…"):

    # ── KPI CARDS ────────────────────────────────────────────────────────

    st.markdown("### 📋 At a Glance")
    n = len(filtered)
    pos_pct = (filtered["airline_sentiment"] == "positive").sum() / max(n, 1) * 100
    neg_pct = (filtered["airline_sentiment"] == "negative").sum() / max(n, 1) * 100
    agree = (filtered["airline_sentiment"] == filtered["vader_label"]).sum()
    agree_pct = agree / max(n, 1) * 100

    if n:
        pos_rate = (
            filtered[filtered["airline_sentiment"]=="positive"]
            .groupby("airline").size()
            / filtered.groupby("airline").size()
        ).fillna(0)
        best_airline = pos_rate.idxmax()
        peak_hr = filtered["hour"].mode().iloc[0]
    else:
        best_airline, peak_hr = "N/A", 0

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, lbl, val in [
        (c1, "Total Tweets",         f"{n:,}"),
        (c2, "Positive %",           f"{pos_pct:.1f}%"),
        (c3, "Negative %",           f"{neg_pct:.1f}%"),
        (c4, "VADER Agreement",      f"{agree_pct:.1f}%"),
        (c5, "Most Positive Airline", best_airline),
    ]:
        col.markdown(
            f'<div class="kpi"><p class="val">{val}</p><p class="lbl">{lbl}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    if n == 0:
        st.warning("No tweets match the current filters. Try selecting different airlines or sentiments.")
        st.stop()

    # ═══════════════════════════════════════════════════════════════════════
    #  TABS — only render selected modules
    # ═══════════════════════════════════════════════════════════════════════

    # Build only the tabs the user asked for
    tab_labels = [m for m in ALL_MODULES if m in active_modules]
    tabs = st.tabs(tab_labels)
    tab_map = {label: tab for label, tab in zip(tab_labels, tabs)}

    # ── TAB: Sentiment Overview ───────────────────────────────────────────

    if "📊 Sentiment Overview" in tab_map:
        with tab_map["📊 Sentiment Overview"]:
            st.subheader("Sentiment Distribution")
            left, right = st.columns([1, 3])
            mode = left.radio("Chart type", ["Bar", "Donut"], label_visibility="collapsed")
            agg = sentiment_stats(filtered)

            if mode == "Bar":
                fig = px.bar(
                    agg, x="sentiment", y="count", color="sentiment",
                    color_discrete_map=SENTIMENT_COLORS, text="count",
                    template=CFG.plotly_template,
                )
                fig.update_traces(textposition="outside")
            else:
                fig = px.pie(
                    agg, names="sentiment", values="count", color="sentiment",
                    color_discrete_map=SENTIMENT_COLORS, hole=0.45,
                    template=CFG.plotly_template,
                )
            fig.update_layout(height=440, margin=dict(t=25, b=25))
            right.plotly_chart(fig, use_container_width=True)

            # Hourly volume stacked area
            st.subheader("Tweet Volume by Hour")
            hv = filtered.groupby(["hour","airline_sentiment"]).size().reset_index(name="tweets")
            hv_fig = px.area(
                hv, x="hour", y="tweets", color="airline_sentiment",
                color_discrete_map=SENTIMENT_COLORS, template=CFG.plotly_template,
                labels={"hour":"Hour (UTC offset)","tweets":"Tweets","airline_sentiment":"Sentiment"},
            )
            hv_fig.update_layout(height=360, margin=dict(t=15,b=15))
            st.plotly_chart(hv_fig, use_container_width=True)

    # ── TAB: VADER vs Labels ──────────────────────────────────────────────

    if "🧪 VADER vs Labels" in tab_map:
        with tab_map["🧪 VADER vs Labels"]:
            st.subheader("Live VADER Scoring vs Dataset Labels")
            st.caption(
                "Each tweet was re-scored using VADER (a rule-based NLP model). "
                "This tab compares VADER's output against the original crowd-sourced labels."
            )

            # Confusion-style heatmap
            cross = pd.crosstab(
                filtered["airline_sentiment"], filtered["vader_label"],
                rownames=["Dataset Label"], colnames=["VADER Label"],
            )
            heat_fig = px.imshow(
                cross, text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="VADER Predicted", y="Dataset Label", color="Tweets"),
                template=CFG.plotly_template,
            )
            heat_fig.update_layout(height=420, margin=dict(t=25, b=25))
            st.plotly_chart(heat_fig, use_container_width=True)

            # Agreement % per airline
            st.subheader("Label Agreement Rate by Airline")
            agree_by_airline = (
                filtered.groupby("airline")
                .apply(lambda g: (g["airline_sentiment"] == g["vader_label"]).mean() * 100)
                .reset_index(name="agreement_pct")
            )
            agree_fig = px.bar(
                agree_by_airline.sort_values("agreement_pct"),
                x="agreement_pct", y="airline", orientation="h",
                color="agreement_pct",
                color_continuous_scale="Emrld",
                template=CFG.plotly_template,
                labels={"agreement_pct": "Agreement %", "airline": ""},
            )
            agree_fig.update_layout(height=380, margin=dict(t=15, b=15), showlegend=False)
            st.plotly_chart(agree_fig, use_container_width=True)

            # Compound score distribution
            st.subheader("VADER Compound Score Distribution")
            comp_fig = px.histogram(
                filtered, x="vader_compound", color="airline_sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                nbins=60, barmode="overlay", opacity=0.65,
                template=CFG.plotly_template,
                labels={"vader_compound":"Compound Score","airline_sentiment":"Dataset Label"},
            )
            comp_fig.update_layout(height=380, margin=dict(t=15,b=15))
            st.plotly_chart(comp_fig, use_container_width=True)

    # ── TAB: Airline Comparison ───────────────────────────────────────────

    if "🏢 Airline Comparison" in tab_map:
        with tab_map["🏢 Airline Comparison"]:
            st.subheader("Sentiment Breakdown per Airline")
            ab_fig = px.histogram(
                filtered, x="airline", color="airline_sentiment", barmode="group",
                color_discrete_map=SENTIMENT_COLORS, template=CFG.plotly_template,
                labels={"airline":"Airline","airline_sentiment":"Sentiment"},
            )
            ab_fig.update_layout(height=480, margin=dict(t=15,b=15))
            st.plotly_chart(ab_fig, use_container_width=True)

            # Radar chart
            st.subheader("Airline Radar Comparison")
            pct = airline_sentiment_pct(filtered)
            if not pct.empty and {"positive","neutral","negative"}.issubset(pct.columns):
                avg_conf = filtered.groupby("airline")["airline_sentiment_confidence"].mean().reset_index()
                avg_conf.columns = ["airline","avg_conf"]
                avg_vader = filtered.groupby("airline")["vader_compound"].mean().reset_index()
                avg_vader.columns = ["airline","avg_vader"]
                radar = pct.merge(avg_conf, on="airline").merge(avg_vader, on="airline")

                cats = ["% Positive","% Neutral","% Negative","Avg Confidence","VADER (scaled)"]
                radar_fig = go.Figure()
                for i, row in radar.iterrows():
                    radar_fig.add_trace(go.Scatterpolar(
                        r=[
                            row.get("positive",0)*100,
                            row.get("neutral",0)*100,
                            row.get("negative",0)*100,
                            row.get("avg_conf",0)*100,
                            (row.get("avg_vader",0)+1)*50,   # scale -1..1 → 0..100
                        ],
                        theta=cats, fill="toself",
                        name=row["airline"],
                        line=dict(color=AIRLINE_COLORS[i % len(AIRLINE_COLORS)]),
                        opacity=0.7,
                    ))
                radar_fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0,100])),
                    height=540, template=CFG.plotly_template, margin=dict(t=40,b=40),
                )
                st.plotly_chart(radar_fig, use_container_width=True)

            # Sentiment heatmap: airline × hour
            st.subheader("Airline × Hour Heatmap")
            heat_data = (
                filtered.groupby(["airline","hour"]).size()
                .reset_index(name="tweets")
                .pivot(index="airline", columns="hour", values="tweets")
                .fillna(0)
            )
            aheat = px.imshow(
                heat_data, text_auto=True,
                color_continuous_scale="Viridis",
                labels=dict(x="Hour", y="Airline", color="Tweets"),
                template=CFG.plotly_template, aspect="auto",
            )
            aheat.update_layout(height=380, margin=dict(t=15,b=15))
            st.plotly_chart(aheat, use_container_width=True)

    # ── TAB: Text Features ────────────────────────────────────────────────

    if "🔬 Text Features" in tab_map:
        with tab_map["🔬 Text Features"]:
            st.subheader("Engineered Text Features")
            st.caption(
                "Each tweet was processed to extract character count, word count, "
                "number of @mentions, #hashtags, and URL presence."
            )

            # Distribution of word count by sentiment
            wc_fig = px.box(
                filtered, x="airline_sentiment", y="word_count",
                color="airline_sentiment", color_discrete_map=SENTIMENT_COLORS,
                template=CFG.plotly_template,
                labels={"airline_sentiment":"Sentiment","word_count":"Words per Tweet"},
            )
            wc_fig.update_layout(height=420, showlegend=False, margin=dict(t=15,b=15))
            st.plotly_chart(wc_fig, use_container_width=True)

            # Feature correlation heatmap
            st.subheader("Feature Correlation Matrix")
            corr_cols = [
                "airline_sentiment_confidence","char_count","word_count",
                "mention_count","hashtag_count","has_url",
                "vader_compound","vader_pos","vader_neg",
            ]
            valid_cols = [c for c in corr_cols if c in filtered.columns]
            corr_matrix = filtered[valid_cols].corr()

            corr_fig = px.imshow(
                corr_matrix, text_auto=".2f",
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                template=CFG.plotly_template,
            )
            corr_fig.update_layout(height=520, margin=dict(t=15,b=15))
            st.plotly_chart(corr_fig, use_container_width=True)

            # Scatter: word count vs VADER
            st.subheader("Word Count vs VADER Compound")
            sc_fig = px.scatter(
                filtered.sample(min(3000, len(filtered))),
                x="word_count", y="vader_compound",
                color="airline_sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                opacity=0.45, template=CFG.plotly_template,
                labels={"word_count":"Word Count","vader_compound":"VADER Compound"},
            )
            sc_fig.update_layout(height=420, margin=dict(t=15,b=15))
            st.plotly_chart(sc_fig, use_container_width=True)

    # ── TAB: Negative Reasons ─────────────────────────────────────────────

    if "⚠️ Negative Reasons" in tab_map:
        with tab_map["⚠️ Negative Reasons"]:
            st.subheader("Why Are Travellers Unhappy?")
            neg_sub = filtered[
                (filtered["airline_sentiment"]=="negative")
                & filtered["negativereason"].notna()
                & (filtered["negativereason"]!="")
            ]

            if neg_sub.empty:
                st.info("No negative-reason data for the current filters.")
            else:
                # Treemap
                reason_ct = neg_sub.groupby(["airline","negativereason"]).size().reset_index(name="tweets")
                tree = px.treemap(
                    reason_ct, path=["negativereason","airline"], values="tweets",
                    color="tweets", color_continuous_scale="Reds",
                    template=CFG.plotly_template,
                )
                tree.update_layout(height=560, margin=dict(t=15,b=15))
                st.plotly_chart(tree, use_container_width=True)

                # Sankey: airline → reason
                st.subheader("Flow: Airline → Complaint Category")
                airlines_list = reason_ct["airline"].unique().tolist()
                reasons_list  = reason_ct["negativereason"].unique().tolist()
                src = [airlines_list.index(a) for a in reason_ct["airline"]]
                tgt = [len(airlines_list) + reasons_list.index(r) for r in reason_ct["negativereason"]]
                sankey = go.Figure(go.Sankey(
                    node=dict(
                        label=airlines_list + reasons_list,
                        color=AIRLINE_COLORS[:len(airlines_list)] + ["#fca5a5"]*len(reasons_list),
                    ),
                    link=dict(
                        source=src, target=tgt,
                        value=reason_ct["tweets"].tolist(),
                        color="rgba(239,68,68,0.25)",
                    ),
                ))
                sankey.update_layout(height=520, margin=dict(t=25,b=25), template=CFG.plotly_template)
                st.plotly_chart(sankey, use_container_width=True)

    # ── TAB: Word Clouds ──────────────────────────────────────────────────

    if "☁️ Word Clouds" in tab_map:
        with tab_map["☁️ Word Clouds"]:
            st.subheader("Most Frequent Words by Sentiment")
            available_sents = [s for s in ["positive","neutral","negative"] if s in active_sentiments]
            wc_pick = st.radio(
                "Sentiment", available_sents,
                horizontal=True, key="wc_radio",
            )
            wc_data = filtered[filtered["airline_sentiment"]==wc_pick]
            if wc_data.empty:
                st.info("No tweets for this sentiment.")
            else:
                corpus = " ".join(wc_data["text"].dropna())
                wc_figure = build_wordcloud(corpus)
                st.pyplot(wc_figure)
                plt.close(wc_figure)

    # ── TAB: Geo & Time ───────────────────────────────────────────────────

    if "🗺️ Geo & Time" in tab_map:
        with tab_map["🗺️ Geo & Time"]:
            st.subheader("Where & When Are People Tweeting?")
            sel_hour = st.slider("Hour of day", 0, 23, 12)
            hr_slice = filtered[filtered["hour"]==sel_hour]
            st.markdown(
                f"**{len(hr_slice):,}** tweets between "
                f"**{sel_hour}:00** – **{(sel_hour+1)%24}:00**"
            )
            pts = parse_coordinates(hr_slice)
            if pts.empty:
                st.warning("No geo-tagged tweets for this hour.")
            else:
                st.map(pts.sample(min(CFG.map_sample_cap, len(pts))))

            # Day-of-week bar
            st.subheader("Tweets by Day of Week")
            day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            day_ct = filtered["weekday"].value_counts().reindex(day_order).fillna(0).reset_index()
            day_ct.columns = ["day","tweets"]
            day_fig = px.bar(
                day_ct, x="day", y="tweets", color="tweets",
                color_continuous_scale="Viridis",
                template=CFG.plotly_template,
            )
            day_fig.update_layout(height=360, showlegend=False, margin=dict(t=15,b=15))
            st.plotly_chart(day_fig, use_container_width=True)

            with st.expander("Raw data for selected hour"):
                st.dataframe(
                    hr_slice[["airline","airline_sentiment","text","tweet_created"]],
                    use_container_width=True,
                )

    # ── TAB: Tweet Search ─────────────────────────────────────────────────

    if "🔎 Tweet Search" in tab_map:
        with tab_map["🔎 Tweet Search"]:
            st.subheader("Search Tweets")
            query = st.text_input("Keyword or phrase", placeholder="e.g. delay, rude, amazing …")
            if query:
                mask = filtered["text"].str.contains(query, case=False, na=False)
                results = filtered[mask].sort_values("tweet_created", ascending=False)
                st.markdown(f"**{len(results):,}** tweets matching *\"{query}\"*")
                if not results.empty:
                    rs = results["airline_sentiment"].value_counts()
                    m1,m2,m3 = st.columns(3)
                    m1.metric("Positive", rs.get("positive",0))
                    m2.metric("Neutral",  rs.get("neutral",0))
                    m3.metric("Negative", rs.get("negative",0))

                    # VADER stats for search results
                    avg_v = results["vader_compound"].mean()
                    st.caption(
                        f"Average VADER compound for results: **{avg_v:+.3f}** "
                        f"({'🟢 positive' if avg_v>=0.05 else '🔴 negative' if avg_v<=-0.05 else '🟡 neutral'})"
                    )

                    st.dataframe(
                        results[["airline","airline_sentiment","vader_label","vader_compound","text","tweet_created"]]
                        .head(CFG.search_result_cap),
                        use_container_width=True,
                    )
                else:
                    st.info("No matches — try a different keyword.")

# ═══════════════════════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    "<div style='text-align:center;opacity:0.55;font-size:0.82rem;'>"
    "Built by <strong>Aditya Yashovardhan</strong> &nbsp;·&nbsp; "
    "Dataset: Kaggle Twitter US Airline Sentiment &nbsp;·&nbsp; "
    "NLP: VADER Sentiment · Streamlit &amp; Plotly"
    "</div>",
    unsafe_allow_html=True,
)
