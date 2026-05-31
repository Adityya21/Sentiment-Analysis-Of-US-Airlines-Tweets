<div align="center">

# 🛫 US Airline Tweet Sentiment Dashboard

**An intermediate NLP & data analysis project that goes beyond the basics.**

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/VADER_NLP-8E75B2?style=flat-square"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/Dataset-GTZAN-22c55e?style=flat-square"/>
  <img src="https://img.shields.io/badge/License-MIT-22c55e?style=flat-square"/>
</p>

*Pre-labelled crowd sentiment · Live VADER scoring · Text feature engineering · Advanced interactive visualisations*

</div>

---

## Overview

This dashboard analyses ~14,600 tweets directed at US airlines, sourced from the [Kaggle Twitter US Airline Sentiment dataset](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (February 2015). It combines **pre-labelled crowd-sourced sentiment** with **real-time VADER NLP scoring**, engineers rich text features from raw tweet text, and surfaces insights across eight interactive analysis modules — all inside a single Streamlit app.

Not another bar chart dashboard. This one explains *why* passengers feel the way they do.

---

## ✨ What Makes This Different

| Capability | Detail |
|---|---|
| 🤖 **Live VADER Scoring** | Every tweet is re-scored at load time with VADER; results are compared against crowd-sourced labels in a confusion-style heatmap |
| 🔬 **Text Feature Engineering** | Character count, word count, `@mention` count, `#hashtag` count, and URL detection are extracted and correlated with sentiment |
| 📊 **Advanced Visualisations** | Sankey diagrams, radar charts, correlation matrices, airline × hour heatmaps — not just bar charts |
| 🎛️ **Global Filter Architecture** | Sidebar filter panel propagates airline and sentiment selections to every tab simultaneously |
| ⬇️ **Data Export** | One-click CSV download of the currently filtered dataset |

---

## 📊 Dashboard Modules

| Tab | What It Shows |
|-----|---------------|
| **📊 Sentiment Overview** | Distribution (bar / donut toggle) + hourly stacked-area volume chart |
| **🧪 VADER vs Labels** | Confusion heatmap · per-airline agreement rate · compound-score histogram |
| **🏢 Airline Comparison** | Grouped bar chart · radar chart (positive %, confidence, VADER) · airline × hour heatmap |
| **🔬 Text Features** | Word-count box plots · feature correlation matrix · word count vs VADER scatter |
| **⚠️ Negative Reasons** | Treemap of complaint categories + Sankey flow (airline → reason) |
| **☁️ Word Clouds** | Dynamic word cloud per sentiment class |
| **🗺️ Geo & Time** | Map of geo-tagged tweets by hour + day-of-week distribution |
| **🔎 Tweet Search** | Keyword search with live sentiment breakdown and average VADER score |

---

## 🛠️ Tech Stack

```
Framework    →  Streamlit 1.30+
Data         →  Pandas · NumPy
Visualisation→  Plotly (bar, pie, heatmap, treemap, radar, Sankey, scatter, area)
NLP          →  VADER Sentiment (vaderSentiment)
Word Clouds  →  Matplotlib · WordCloud
Language     →  Python 3.10+
```

---

## ⚙️ Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/airline-tweet-sentiment.git
cd airline-tweet-sentiment

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the dashboard
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

> The app loads and engineers features from `Tweets.csv` automatically on first run — cached for instant subsequent use.

---

## 🗂️ Project Structure

```
airline-tweet-sentiment/
├── app.py              # Main Streamlit application (modular, typed, cached)
├── Tweets.csv          # Kaggle Twitter US Airline Sentiment dataset
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🧠 How It Works

### 1. Data Loading & Caching
The dataset is loaded once and cached via `@st.cache_data`. Datetime fields are parsed, and five new columns are engineered from raw tweet text before any chart is drawn.

### 2. Feature Engineering
```python
df["char_count"]    = df["text"].str.len()
df["word_count"]    = df["text"].str.split().str.len()
df["mention_count"] = df["text"].apply(lambda t: len(re.findall(r"@\w+", str(t))))
df["hashtag_count"] = df["text"].apply(lambda t: len(re.findall(r"#\w+", str(t))))
df["has_url"]       = df["text"].str.contains(r"https?://", case=False, na=False).astype(int)
```

### 3. Live VADER Scoring
Every tweet receives a real-time VADER compound score (`-1` to `+1`). The resulting label (`positive` / `neutral` / `negative`) is compared to the crowd-sourced label in the **VADER vs Labels** tab.

```python
vader = SentimentIntensityAnalyzer()
df["vader_compound"] = df["text"].apply(lambda t: vader.polarity_scores(str(t))["compound"])
df["vader_label"]    = df["vader_compound"].apply(
    lambda c: "positive" if c >= 0.05 else ("negative" if c <= -0.05 else "neutral")
)
```

### 4. Global Filters
Airline and sentiment selections in the sidebar propagate to all 8 analysis tabs simultaneously — no per-tab filter juggling.

---

## 📦 Dataset

**Twitter US Airline Sentiment** — [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)

| Property | Value |
|---|---|
| Tweets | ~14,600 |
| Airlines | American, Delta, Southwest, United, US Airways, Virgin America |
| Sentiment classes | Positive · Neutral · Negative |
| Period | February 2015 |
| Format | `.csv` |

Key columns used: `airline_sentiment`, `airline_sentiment_confidence`, `negativereason`, `airline`, `text`, `tweet_created`, `tweet_coord`

---

## 🚀 Possible Extensions

- Swap VADER for a fine-tuned transformer (`cardiffnlp/twitter-roberta-base-sentiment`)
- Add date-range filters and per-airline time-series trends
- Deploy to [Streamlit Community Cloud](https://streamlit.io/cloud) or containerise with Docker
- Integrate live tweet streaming via the X (Twitter) API

---

## 👤 Author

**Aditya Yashovardhan**

---

## 📄 Licence

MIT — open-source and free to use with attribution.

---

<div align="center">
<sub>Dataset: Kaggle Twitter US Airline Sentiment &nbsp;·&nbsp; NLP: VADER Sentiment &nbsp;·&nbsp; Built with Streamlit & Plotly</sub>
</div>