import re
import time
import hashlib
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
)

# PAGE CONFIG
st.set_page_config(
    page_title="CineSense | IMDB Sentiment Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# COLOR PALETTE  (high-contrast cinema / marquee theme)
BG = "#0B0E14"           # deep navy-black background
CARD = "#161C27"         # card surface, clearly lighter than BG
CARD_BORDER = "#2E3646"
ACCENT_GOLD = "#F2B93B"      # warm marquee gold — headings, primary accent
ACCENT_GOLD_SOFT = "#FCE2A0"  # lighter gold for large gradient titles only
ACCENT_TEAL = "#3FD7C2"      # secondary accent — links, highlights
POSITIVE = "#33D17A"     # bright, legible green
NEGATIVE = "#FF5C77"     # bright, legible rose-red
TEXT_MAIN = "#F5F7FA"    # near-white body text — high contrast on BG/CARD
TEXT_MUTED = "#B9C0CE"   # light muted gray, still readable on dark cards
PLOTLY_TEMPLATE = "plotly_dark"

# GLOBAL CSS
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: {TEXT_MAIN};
}}

.stApp {{
    background:
        radial-gradient(circle at 10% -10%, rgba(242,185,59,0.07), transparent 40%),
        radial-gradient(circle at 90% 0%, rgba(63,215,194,0.06), transparent 35%),
        {BG};
}}

/* Hide default streamlit chrome we don't want */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}

p, li, span, label, .stMarkdown {{
    color: {TEXT_MAIN};
}}

/* ---- Top app bar ---- */
.app-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.6rem 0 0.2rem 0;
    margin-bottom: 0.2rem;
}}
.app-bar-title {{
    font-family: 'Playfair Display', serif;
    font-weight: 800;
    font-size: 2.1rem;
    background: linear-gradient(90deg, {ACCENT_GOLD_SOFT}, {ACCENT_GOLD} 55%, #C8871E 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.app-bar-sub {{
    color: {TEXT_MUTED};
    font-size: 0.95rem;
    margin-top: -0.35rem;
}}

/* Hero / marquee title (Overview tab) */
.marquee-title {{
    font-family: 'Playfair Display', serif;
    font-weight: 800;
    font-size: 2.6rem;
    line-height: 1.08;
    background: linear-gradient(90deg, {ACCENT_GOLD_SOFT}, {ACCENT_GOLD} 50%, #C8871E 95%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.1rem;
    letter-spacing: 0.3px;
}}
.marquee-sub {{
    color: {TEXT_MUTED};
    font-size: 1.05rem;
    font-weight: 400;
    margin-top: 0;
}}
.film-strip {{
    height: 8px;
    width: 100%;
    background: repeating-linear-gradient(90deg, {ACCENT_GOLD} 0px, {ACCENT_GOLD} 14px, transparent 14px, transparent 28px);
    opacity: 0.6;
    border-radius: 4px;
    margin: 0.5rem 0 1.5rem 0;
}}

/* ---- Top tab navigation ---- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
    background: {CARD};
    border: 1px solid {CARD_BORDER};
    border-radius: 14px;
    padding: 6px;
    margin-bottom: 1.4rem;
    flex-wrap: wrap;
}}
.stTabs [data-baseweb="tab"] {{
    height: 46px;
    border-radius: 10px;
    padding: 0 18px;
    color: {TEXT_MUTED};
    font-weight: 600;
    font-size: 0.95rem;
    background: transparent;
    transition: all 0.15s ease-in-out;
}}
.stTabs [data-baseweb="tab"]:hover {{
    color: {ACCENT_GOLD_SOFT};
    background: rgba(242,185,59,0.08);
}}
.stTabs [aria-selected="true"] {{
    background: linear-gradient(135deg, rgba(242,185,59,0.22), rgba(242,185,59,0.08)) !important;
    color: {ACCENT_GOLD_SOFT} !important;
    box-shadow: inset 0 0 0 1px rgba(242,185,59,0.55);
}}
.stTabs [data-baseweb="tab-highlight"] {{
    background-color: {ACCENT_GOLD};
}}
.stTabs [data-baseweb="tab-border"] {{
    display: none;
}}

/* Section headers */
.section-header {{
    font-family: 'Playfair Display', serif;
    font-weight: 700;
    font-size: 1.55rem;
    color: {TEXT_MAIN};
    border-left: 5px solid {ACCENT_GOLD};
    padding-left: 0.75rem;
    margin: 1.3rem 0 0.9rem 0;
}}
.section-caption {{
    color: {TEXT_MUTED};
    margin-top: -0.5rem;
    margin-bottom: 1.1rem;
    font-size: 0.95rem;
}}

/* Metric / stat cards */
.stat-card {{
    background: linear-gradient(155deg, {CARD}, #10141C);
    border: 1px solid {CARD_BORDER};
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    text-align: left;
    box-shadow: 0 4px 18px rgba(0,0,0,0.3);
}}
.stat-value {{
    font-family: 'Playfair Display', serif;
    font-size: 2.0rem;
    font-weight: 700;
    color: {ACCENT_GOLD_SOFT};
    margin-bottom: 0.15rem;
}}
.stat-label {{
    color: {TEXT_MUTED};
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}}

/* Text preview cards (cleaning lab, sample reviews) */
.text-card {{
    background: {CARD};
    border: 1px solid {CARD_BORDER};
    border-radius: 12px;
    padding: 1rem 1.15rem;
    font-size: 0.92rem;
    line-height: 1.5;
}}
.text-card-muted {{ color: {TEXT_MAIN}; }}
.text-card-accent {{ color: {ACCENT_TEAL}; }}

/* Verdict banners for predictions */
.verdict-positive {{
    background: linear-gradient(120deg, rgba(51,209,122,0.20), rgba(51,209,122,0.04));
    border: 1px solid rgba(51,209,122,0.55);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
}}
.verdict-negative {{
    background: linear-gradient(120deg, rgba(255,92,119,0.20), rgba(255,92,119,0.04));
    border: 1px solid rgba(255,92,119,0.55);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
}}
.verdict-title {{
    font-family: 'Playfair Display', serif;
    font-size: 1.85rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
}}
.verdict-meta {{
    color: {TEXT_MAIN};
    opacity: 0.85;
}}

/* Sentiment badge cards on Overview */
.review-card {{
    margin-bottom: 0.6rem;
    padding: 1rem 1.15rem;
}}
.review-badge {{
    font-weight: 700;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}
.review-text {{
    color: {TEXT_MAIN};
    font-size: 0.9rem;
    margin-top: 0.35rem;
}}

/* Sidebar tweaks */
section[data-testid="stSidebar"] {{
    background: #090B10;
    border-right: 1px solid {CARD_BORDER};
}}
section[data-testid="stSidebar"] * {{
    color: {TEXT_MAIN};
}}

/* Dataframe corners */
[data-testid="stDataFrame"] {{
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid {CARD_BORDER};
}}

hr {{
    border-color: {CARD_BORDER} !important;
}}

.small-note {{
    color: {TEXT_MUTED};
    font-size: 0.82rem;
}}

/* Buttons */
.stButton > button {{
    border-radius: 10px;
    border: 1px solid {CARD_BORDER};
    background: {CARD};
    color: {TEXT_MAIN};
    font-weight: 600;
}}
.stButton > button:hover {{
    border-color: {ACCENT_GOLD};
    color: {ACCENT_GOLD_SOFT};
}}
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {ACCENT_GOLD}, #C8871E);
    border: none;
    color: #14110A;
}}
.stButton > button[kind="primary"]:hover {{
    color: #14110A;
    filter: brightness(1.08);
}}
</style>
""", unsafe_allow_html=True)

# STOPWORDS (self-contained, no external downloads needed)
STOPWORDS = set("""
i me my myself we our ours ourselves you you're you've you'll you'd your yours
yourself yourselves he him his himself she she's her hers herself it it's its
itself they them their theirs themselves what which who whom this that that'll
these those am is are was were be been being have has had having do does did
doing a an the and but if or because as until while of at by for with about
against between into through during before after above below to from up down
in out on off over under again further then once here there when where why
how all any both each few more most other some such no nor not only own same
so than too very s t can will just don don't should should've now d ll m o
re ve y ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't
hasn hasn't haven haven't isn isn't ma mightn mightn't mustn mustn't needn
needn't shan shan't shouldn shouldn't wasn wasn't weren weren't won won't
wouldn wouldn't
""".split())

# TEXT CLEANING (mirrors the notebook's clean_text)
def clean_text(text: str) -> str:
    text = re.sub(r"<.*?>", " ", str(text))
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


@st.cache_data(show_spinner=False)
def apply_cleaning(reviews: pd.Series) -> pd.Series:
    return reviews.apply(clean_text)


# DATA LOADING
CANDIDATE_PATHS = [
    "IMDB_Dataset.csv",
    "/mnt/user-data/uploads/IMDB_Dataset.csv",
    "data/IMDB_Dataset.csv",
]

DEMO_REVIEWS = [
    ("This movie was an absolute masterpiece, the acting was superb and the story kept me hooked from start to finish!", "positive"),
    ("Waste of time. Terrible plot, bad acting, I want my two hours back.", "negative"),
    ("A charming, funny, and surprisingly touching film. I would watch it again in a heartbeat.", "positive"),
    ("Boring, predictable, and way too long. I nearly fell asleep halfway through.", "negative"),
    ("Brilliant direction and a career-best performance from the lead actor. Highly recommended!", "positive"),
    ("The dialogue was cringeworthy and the pacing was all over the place. Disappointing.", "negative"),
    ("One of the best films I've seen this year. Beautiful cinematography and a gripping script.", "positive"),
    ("I really wanted to like this but the plot holes were impossible to ignore.", "negative"),
    ("A heartwarming story with genuine emotion behind every scene. Loved it.", "positive"),
    ("Poorly written, poorly acted, and poorly edited. Skip this one.", "negative"),
    ("An emotional rollercoaster with a stunning final act. I cried happy tears.", "positive"),
    ("Flat characters, a lazy script, and special effects that looked dated.", "negative"),
    ("The chemistry between the leads made every scene feel alive and real.", "positive"),
    ("It dragged on forever and never really went anywhere. A real slog.", "negative"),
    ("Sharp writing, gorgeous visuals, and a soundtrack that still gives me chills.", "positive"),
    ("The plot was nonsensical and the jokes fell completely flat.", "negative"),
    ("A bold, original film that took risks and paid off beautifully.", "positive"),
    ("Overacted, overlong, and over-hyped. I expected so much more.", "negative"),
    ("Every performance felt genuine, and the ending stuck with me for days.", "positive"),
    ("A confusing mess with an ending that made no sense at all.", "negative"),
    ("Funny, sharp, and surprisingly heartfelt — a great watch with friends.", "positive"),
    ("The acting was wooden and the script felt like a first draft.", "negative"),
    ("A gripping thriller that kept me guessing until the very last minute.", "positive"),
    ("Cheap looking sets and a story that goes absolutely nowhere.", "negative"),
    ("Visually stunning with a score that elevates every single scene.", "positive"),
    ("I couldn't connect with any of the characters, sadly.", "negative"),
    ("A wonderfully written character study, subtle and deeply moving.", "positive"),
    ("Predictable twists and dialogue that felt ripped from a soap opera.", "negative"),
    ("Smart, funny, and endlessly rewatchable — an instant favorite.", "positive"),
    ("The pacing killed any tension the story might have had.", "negative"),
    ("A joyful, feel-good film that left the whole theater smiling.", "positive"),
    ("Underwhelming from start to finish, with a baffling final twist.", "negative"),
    ("Confident direction and a lead performance that carries the whole film.", "positive"),
    ("Not a single likable character, and the runtime feels endless.", "negative"),
    ("This is the kind of film you think about for weeks afterward.", "positive"),
    ("A forgettable, generic story with nothing new to offer.", "negative"),
    ("Tender, funny, and beautifully shot — everything I wanted it to be.", "positive"),
    ("The editing was choppy and the plot barely holds together.", "negative"),
    ("An instant classic with career-defining performances all around.", "positive"),
    ("A disappointing sequel that squanders everything that made the original great.", "negative"),
]  # small self-contained fallback so the app never fully breaks


@st.cache_data(show_spinner=False)
def load_from_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    import io
    return pd.read_csv(io.BytesIO(file_bytes))


def get_dataset():
    """Try local paths first, then sidebar upload, then a tiny demo fallback."""
    for p in CANDIDATE_PATHS:
        try:
            df = load_from_path(p)
            if {"review", "sentiment"}.issubset(df.columns):
                return df, f"Loaded automatically from `{p}`"
        except Exception:
            continue

    uploaded = st.sidebar.file_uploader(
        " Upload IMDB_Dataset.csv", type=["csv"],
        help="CSV must contain 'review' and 'sentiment' columns."
    )
    if uploaded is not None:
        try:
            df = load_from_bytes(uploaded.getvalue())
            if {"review", "sentiment"}.issubset(df.columns):
                return df, "Loaded from your uploaded file"
            else:
                st.sidebar.error("CSV must have 'review' and 'sentiment' columns.")
        except Exception as e:
            st.sidebar.error(f"Couldn't read that file: {e}")

    st.sidebar.warning("Using a small built-in demo dataset (40 rows) so you can still explore the app.")
    demo_df = pd.DataFrame(DEMO_REVIEWS, columns=["review", "sentiment"])
    return demo_df, "Demo fallback dataset (upload the real CSV in the sidebar for full results)"


# MODEL TRAINING (cached resource, keyed by data hash + params)
@st.cache_resource(show_spinner=True)
def train_models(_df_hash, clean_reviews, labels, max_features, ngram_max, test_size, model_names):
    ngram_range = (1, ngram_max)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        clean_reviews, labels, test_size=test_size, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, min_df=2)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    all_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(C=1.0, max_iter=5000),
    }
    models = {name: m for name, m in all_models.items() if name in model_names}

    results = {}
    roc_data = {}
    trained = {}

    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        y_pred = model.predict(X_test)

        results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "train_time_sec": train_time,
        }

        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
        else:
            scores = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_data[name] = (fpr.tolist(), tpr.tolist(), float(auc(fpr, tpr)))
        trained[name] = model

    cms = {name: confusion_matrix(y_test, trained[name].predict(X_test)).tolist() for name in models}

    return {
        "vectorizer": vectorizer,
        "models": trained,
        "results": results,
        "roc_data": roc_data,
        "confusion_matrices": cms,
        "y_test": y_test.tolist(),
    }


def hash_series(s: pd.Series) -> str:
    return hashlib.md5(pd.util.hash_pandas_object(s, index=False).values.tobytes()).hexdigest()


# SMALL PLOTTING HELPERS
def stat_card(col, value, label):
    col.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{value}</div>
        <div class="stat-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def section(title, caption=None):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


def styled_wordcloud(text, colormap):
    if not text.strip():
        text = "no words available"
    wc = WordCloud(
        width=900, height=480, background_color=BG,
        colormap=colormap, max_words=100, prefer_horizontal=0.9,
        contour_width=0
    ).generate(text)
    return wc.to_array()


# SIDEBAR — GLOBAL CONTROLS (navigation now lives in the top tab bar)
with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center; padding: 0.4rem 0 0.8rem 0;">
        <div style="font-family:'Playfair Display', serif; font-size:1.5rem; font-weight:800; color:{ACCENT_GOLD};">
            🎬 CineSense
        </div>
        <div style="color:{TEXT_MUTED}; font-size:0.82rem;">Control Panel</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

df, source_msg = get_dataset()
df = df.dropna(subset=["review", "sentiment"]).drop_duplicates(subset=["review"]).reset_index(drop=True)
df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
df = df[df["sentiment"].isin(["positive", "negative"])].reset_index(drop=True)

with st.sidebar:
    st.caption(f"📁 {source_msg}")

    max_rows = len(df)
    min_rows = min(200, max_rows)
    if min_rows >= max_rows:
        sample_size = max_rows
        st.caption(f"Using all {max_rows} available rows (dataset is too small to sub-sample).")
    else:
        default_sample = min(6000, max_rows)
        step = max(1, min(50, (max_rows - min_rows) // 10 or 1))
        sample_size = st.slider(
            "Sample size for analysis", min_value=min_rows,
            max_value=max_rows, value=default_sample, step=step,
            help="Smaller samples make the ML training on this page much faster."
        )

    st.divider()
    st.markdown("**⚙️ Model settings**")
    max_features = st.select_slider("TF-IDF max features", options=[2000, 5000, 10000, 20000], value=10000)
    ngram_max = st.select_slider("Max n-gram size", options=[1, 2], value=2)
    test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
    model_names = st.multiselect(
        "Models to train",
        ["Logistic Regression", "Multinomial Naive Bayes", "Linear SVM"],
        default=["Logistic Regression", "Multinomial Naive Bayes", "Linear SVM"],
    )
    st.divider()
    st.markdown(
        '<span class="small-note">Built with Streamlit · scikit-learn · Plotly · WordCloud</span>',
        unsafe_allow_html=True,
    )

if sample_size < max_rows:
    df_sample = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
else:
    df_sample = df.copy()

df_sample["char_len"] = df_sample["review"].str.len()
df_sample["word_len"] = df_sample["review"].str.split().apply(len)
df_sample["has_html"] = df_sample["review"].str.contains(r"<br\s*/?>", regex=True)

# TOP APP BAR + TAB NAVIGATION
st.markdown(f"""
<div class="app-bar">
    <div>
        <div class="app-bar-title">🎬 CineSense</div>
        <div class="app-bar-sub">IMDB Review Sentiment Studio — EDA, NLP & Machine Learning</div>
    </div>
</div>
""", unsafe_allow_html=True)

(tab_overview, tab_eda, tab_cleaning, tab_wordcloud,
 tab_models, tab_interpret, tab_predict) = st.tabs([
    "  Overview",
    "  Exploratory Analysis",
    "  Text Cleaning Lab",
    "  Word Frequency & Clouds",
    "  Model Training & Evaluation",
    "  Model Interpretability",
    "  Try It Yourself",
])

# TAB: OVERVIEW
with tab_overview:
    st.markdown('<div class="marquee-title">Welcome to the Studio</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="marquee-sub">An interactive tour through IMDB movie reviews — '
        'cleaning, exploring, and predicting sentiment with classic NLP + ML.</div>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="film-strip"></div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    stat_card(c1, f"{len(df):,}", "Total Reviews (full set)")
    stat_card(c2, f"{len(df_sample):,}", "Reviews In Current Sample")
    pos_pct = (df_sample["sentiment"] == "positive").mean() * 100
    stat_card(c3, f"{pos_pct:.1f}%", "Positive Share")
    stat_card(c4, f"{df_sample['word_len'].median():.0f}", "Median Words / Review")

    st.write("")
    left, right = st.columns([1.3, 1])

    with left:
        section("What's inside this studio", "Six labs, each mirroring a stage of the notebook pipeline.")
        st.markdown(f"""
<div class="text-card text-card-muted">

- ** Exploratory Analysis** — class balance, review length, HTML noise, duplicates
- ** Text Cleaning Lab** — see the raw → cleaned transformation, try your own text
- ** Word Frequency & Clouds** — the vocabulary that defines positive vs. negative reviews
- ** Model Training & Evaluation** — train Logistic Regression, Naive Bayes & Linear SVM live
- ** Model Interpretability** — which words push predictions positive or negative
- ** Try It Yourself** — type any review and get an instant sentiment verdict

</div>
        """, unsafe_allow_html=True)

    with right:
        section("Sample reviews")
        preview = df_sample.sample(min(4, len(df_sample)), random_state=1)[["sentiment", "review"]]
        for _, row in preview.iterrows():
            badge_color = POSITIVE if row["sentiment"] == "positive" else NEGATIVE
            snippet = row["review"][:180] + ("…" if len(row["review"]) > 180 else "")
            st.markdown(f"""
            <div class="stat-card review-card" style="border-left:4px solid {badge_color};">
                <div class="review-badge" style="color:{badge_color};">{row['sentiment']}</div>
                <div class="review-text">{snippet}</div>
            </div>
            """, unsafe_allow_html=True)

# TAB: EDA
with tab_eda:
    st.markdown('<div class="marquee-title" style="font-size:2.0rem;">Exploratory Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="film-strip"></div>', unsafe_allow_html=True)

    section("Class balance & data quality")
    c1, c2, c3, c4 = st.columns(4)
    stat_card(c1, f"{(df_sample.sentiment == 'positive').sum():,}", "Positive Reviews")
    stat_card(c2, f"{(df_sample.sentiment == 'negative').sum():,}", "Negative Reviews")
    stat_card(c3, f"{df_sample['has_html'].mean()*100:.1f}%", "Contain HTML Tags")
    stat_card(c4, f"{df.duplicated(subset=['review']).sum():,}", "Duplicate Reviews (full set)")

    st.write("")
    col1, col2 = st.columns(2)

    with col1:
        counts = df_sample["sentiment"].value_counts().reindex(["positive", "negative"])
        fig = go.Figure(go.Bar(
            x=counts.index, y=counts.values,
            marker_color=[POSITIVE, NEGATIVE],
            text=counts.values, textposition="outside",
        ))
        fig.update_layout(
            title="Class Distribution", template=PLOTLY_TEMPLATE,
            paper_bgcolor=BG, plot_bgcolor=BG, height=380,
            font_color=TEXT_MAIN, margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig, width='stretch')

    with col2:
        fig = go.Figure()
        for sentiment, color in [("positive", POSITIVE), ("negative", NEGATIVE)]:
            subset = df_sample.loc[df_sample.sentiment == sentiment, "word_len"]
            subset = subset[subset < 1000]
            fig.add_trace(go.Violin(
                y=subset, name=sentiment, line_color=color, fillcolor=color,
                opacity=0.55, box_visible=True, meanline_visible=True,
            ))
        fig.update_layout(
            title="Review Length (words) by Sentiment", template=PLOTLY_TEMPLATE,
            paper_bgcolor=BG, plot_bgcolor=BG, height=380,
            font_color=TEXT_MAIN, margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig, width='stretch')

    col3, col4 = st.columns(2)
    with col3:
        fig = px.histogram(
            df_sample, x="word_len", color="sentiment", nbins=60,
            color_discrete_map={"positive": POSITIVE, "negative": NEGATIVE},
            opacity=0.65, range_x=[0, 1000], barmode="overlay",
        )
        fig.update_layout(
            title="Word Count Distribution", template=PLOTLY_TEMPLATE,
            paper_bgcolor=BG, plot_bgcolor=BG, height=380,
            font_color=TEXT_MAIN, margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig, width='stretch')

    with col4:
        html_counts = df_sample.groupby("sentiment")["has_html"].mean().reindex(["positive", "negative"]) * 100
        fig = go.Figure(go.Bar(
            x=html_counts.index, y=html_counts.values,
            marker_color=[POSITIVE, NEGATIVE], text=[f"{v:.1f}%" for v in html_counts.values],
            textposition="outside",
        ))
        fig.update_layout(
            title="Share of Reviews with Leftover HTML Tags", template=PLOTLY_TEMPLATE,
            paper_bgcolor=BG, plot_bgcolor=BG, height=380,
            font_color=TEXT_MAIN, yaxis_title="% of reviews", margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig, width='stretch')

    with st.expander("📌 Key observations"):
        st.markdown(f"""
- The sampled set is close to balanced: **{(df_sample.sentiment=='positive').mean()*100:.1f}%** positive vs
  **{(df_sample.sentiment=='negative').mean()*100:.1f}%** negative.
- A large share of reviews (**{df_sample['has_html'].mean()*100:.1f}%**) still contain leftover `<br />`
  markup scraped from the source site — this is stripped during cleaning.
- Review length distributions look similar across sentiment classes, so raw length alone is a weak
  predictive signal on its own — the actual *words used* matter far more.
        """)

# TAB: TEXT CLEANING LAB
with tab_cleaning:
    st.markdown('<div class="marquee-title" style="font-size:2.0rem;">Text Cleaning Lab</div>', unsafe_allow_html=True)
    st.markdown('<div class="film-strip"></div>', unsafe_allow_html=True)

    section(
        "The pipeline",
        "Strip HTML & URLs → lowercase → keep letters only → drop stopwords & very short tokens."
    )
    st.code(
        'text = re.sub(r"<.*?>", " ", text)          # remove HTML tags\n'
        'text = re.sub(r"http\\S+|www\\S+", " ", text) # remove URLs\n'
        'text = text.lower()\n'
        'text = re.sub(r"[^a-z\\s]", " ", text)        # keep letters only\n'
        'tokens = [w for w in text.split() if w not in stopwords and len(w) > 2]',
        language="python"
    )

    section("Try it on a real review")
    idx = st.slider("Pick a review from the dataset", 0, len(df_sample) - 1, 0)
    raw = df_sample.iloc[idx]["review"]
    cleaned = clean_text(raw)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Before**")
        st.markdown(
            f'<div class="text-card text-card-muted" style="max-height:280px; overflow-y:auto;">{raw}</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown("**After**")
        st.markdown(
            f'<div class="text-card text-card-accent" style="max-height:280px; overflow-y:auto;">{cleaned}</div>',
            unsafe_allow_html=True,
        )

    section("Try it on your own text")
    custom_text = st.text_area("Paste any text to see how it gets cleaned:",
                                "This movie was <br /> AMAZING!! Check it out at http://example.com ")
    if custom_text:
        st.markdown(f'<div class="text-card text-card-accent">{clean_text(custom_text)}</div>', unsafe_allow_html=True)

# TAB: WORD FREQUENCY & CLOUDS
with tab_wordcloud:
    st.markdown('<div class="marquee-title" style="font-size:2.0rem;">Word Frequency & Clouds</div>', unsafe_allow_html=True)
    st.markdown('<div class="film-strip"></div>', unsafe_allow_html=True)

    with st.spinner("Cleaning text for the current sample…"):
        clean_reviews_wc = apply_cleaning(df_sample["review"])
        df_sample_wc = df_sample.assign(clean_review=clean_reviews_wc.values)

    section("Top words overall")
    all_words = " ".join(df_sample_wc["clean_review"]).split()
    top_overall = Counter(all_words).most_common(20)
    if top_overall:
        words, counts = zip(*top_overall)
        fig = go.Figure(go.Bar(x=counts[::-1], y=words[::-1], orientation="h", marker_color=ACCENT_GOLD))
        fig.update_layout(
            title="Top 20 Words (All Reviews)", template=PLOTLY_TEMPLATE,
            paper_bgcolor=BG, plot_bgcolor=BG, height=520,
            font_color=TEXT_MAIN, margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig, width='stretch')

    section("Word clouds by sentiment")
    col1, col2 = st.columns(2)
    for col, sentiment, cmap in zip([col1, col2], ["positive", "negative"], ["Greens", "Reds"]):
        with col:
            text = " ".join(df_sample_wc.loc[df_sample_wc.sentiment == sentiment, "clean_review"])
            with st.spinner(f"Building {sentiment} word cloud…"):
                img = styled_wordcloud(text, cmap)
            st.image(img, caption=f"{sentiment.capitalize()} Reviews", width='stretch')

    section("Top 15 words per sentiment")
    col3, col4 = st.columns(2)
    for col, sentiment, color in zip([col3, col4], ["positive", "negative"], [POSITIVE, NEGATIVE]):
        with col:
            words_s = " ".join(df_sample_wc.loc[df_sample_wc.sentiment == sentiment, "clean_review"]).split()
            common = Counter(words_s).most_common(15)
            if common:
                labels, vals = zip(*common)
                fig = go.Figure(go.Bar(x=vals[::-1], y=labels[::-1], orientation="h", marker_color=color))
                fig.update_layout(
                    title=f"Top 15 Words — {sentiment.capitalize()}", template=PLOTLY_TEMPLATE,
                    paper_bgcolor=BG, plot_bgcolor=BG, height=460,
                    font_color=TEXT_MAIN, margin=dict(t=50, b=20),
                )
                st.plotly_chart(fig, width='stretch')

# TAB: MODEL TRAINING & EVALUATION
with tab_models:
    st.markdown('<div class="marquee-title" style="font-size:2.0rem;">Model Training & Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="film-strip"></div>', unsafe_allow_html=True)

    if not model_names:
        st.warning("Select at least one model in the sidebar Control Panel to continue.")
    else:
        with st.spinner("Cleaning text…"):
            clean_reviews = apply_cleaning(df_sample["review"])

        labels = (df_sample["sentiment"] == "positive").astype(int).reset_index(drop=True)
        df_hash = hash_series(df_sample["review"])

        with st.spinner("Training models — this runs once per setting and is cached afterward…"):
            bundle = train_models(
                df_hash, clean_reviews.reset_index(drop=True), labels,
                max_features, ngram_max, test_size, tuple(sorted(model_names)),
            )
        st.session_state["_bundle"] = bundle
        st.session_state["_best_model_name"] = max(bundle["results"], key=lambda k: bundle["results"][k]["f1"])

        results = bundle["results"]
        roc_data = bundle["roc_data"]
        cms = bundle["confusion_matrices"]
        best_model_name = st.session_state["_best_model_name"]

        section("Headline metrics")
        cols = st.columns(len(results))
        for col, (name, metrics) in zip(cols, results.items()):
            crown = "👑 " if name == best_model_name else ""
            stat_card(col, f"{metrics['f1']*100:.1f}%", f"{crown}{name} — F1 Score")

        st.write("")
        comp_df = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1"]]
        fig = go.Figure()
        metric_colors = {"accuracy": ACCENT_GOLD, "precision": POSITIVE, "recall": ACCENT_TEAL, "f1": NEGATIVE}
        for metric in comp_df.columns:
            fig.add_trace(go.Bar(name=metric.capitalize(), x=comp_df.index, y=comp_df[metric], marker_color=metric_colors[metric]))
        fig.update_layout(
            title="Model Comparison — Key Metrics", barmode="group", template=PLOTLY_TEMPLATE,
            paper_bgcolor=BG, plot_bgcolor=BG, height=430, yaxis_range=[0, 1],
            font_color=TEXT_MAIN, margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig, width='stretch')

        section("Confusion matrices")
        cols = st.columns(len(cms))
        for col, (name, cm) in zip(cols, cms.items()):
            with col:
                cm = np.array(cm)
                fig = px.imshow(
                    cm, text_auto=True, color_continuous_scale="Tealgrn",
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=["negative", "positive"], y=["negative", "positive"],
                )
                fig.update_layout(
                    title=name, template=PLOTLY_TEMPLATE, paper_bgcolor=BG,
                    font_color=TEXT_MAIN, height=360, margin=dict(t=45, b=10), coloraxis_showscale=False,
                )
                st.plotly_chart(fig, width='stretch')

        section("ROC curves")
        fig = go.Figure()
        palette = [ACCENT_GOLD, POSITIVE, ACCENT_TEAL]
        for (name, (fpr, tpr, roc_auc)), color in zip(roc_data.items(), palette):
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={roc_auc:.3f})", line=dict(color=color, width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color=TEXT_MUTED, dash="dash")))
        fig.update_layout(
            title="ROC Curves — Model Comparison", template=PLOTLY_TEMPLATE,
            paper_bgcolor=BG, plot_bgcolor=BG, height=460, font_color=TEXT_MAIN,
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig, width='stretch')

        with st.expander(" Full metrics table"):
            st.dataframe(pd.DataFrame(results).T.style.format("{:.4f}"), width='stretch')

# TAB: INTERPRETABILITY
with tab_interpret:
    st.markdown('<div class="marquee-title" style="font-size:2.0rem;">Model Interpretability</div>', unsafe_allow_html=True)
    st.markdown('<div class="film-strip"></div>', unsafe_allow_html=True)

    bundle = st.session_state.get("_bundle")
    if bundle is None or "Logistic Regression" not in bundle.get("models", {}):
        st.info("Open the ** Model Training & Evaluation** tab first (with Logistic Regression selected) to unlock this view.")
    else:
        section(
            "Which words drive predictions?",
            "Logistic Regression coefficients show how strongly each TF-IDF term pushes toward positive or negative."
        )

        vectorizer = bundle["vectorizer"]
        lr_model = bundle["models"]["Logistic Regression"]
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = lr_model.coef_[0]

        top_n = st.slider("Number of top words to show", 5, 25, 15)
        top_pos_idx = np.argsort(coefs)[-top_n:]
        top_neg_idx = np.argsort(coefs)[:top_n]

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure(go.Bar(
                x=coefs[top_pos_idx], y=feature_names[top_pos_idx], orientation="h", marker_color=POSITIVE
            ))
            fig.update_layout(
                title="Top Words → Positive Sentiment", template=PLOTLY_TEMPLATE,
                paper_bgcolor=BG, plot_bgcolor=BG, height=520,
                font_color=TEXT_MAIN, margin=dict(t=50, b=20),
            )
            st.plotly_chart(fig, width='stretch')
        with col2:
            fig = go.Figure(go.Bar(
                x=coefs[top_neg_idx], y=feature_names[top_neg_idx], orientation="h", marker_color=NEGATIVE
            ))
            fig.update_layout(
                title="Top Words → Negative Sentiment", template=PLOTLY_TEMPLATE,
                paper_bgcolor=BG, plot_bgcolor=BG, height=520,
                font_color=TEXT_MAIN, margin=dict(t=50, b=20),
            )
            st.plotly_chart(fig, width='stretch')

# TAB: TRY IT YOURSELF
with tab_predict:
    st.markdown('<div class="marquee-title" style="font-size:2.0rem;">Try It Yourself</div>', unsafe_allow_html=True)
    st.markdown('<div class="film-strip"></div>', unsafe_allow_html=True)

    bundle = st.session_state.get("_bundle")
    if bundle is None or not bundle.get("models"):
        st.info("Open the ** Model Training & Evaluation** tab first to train a model, then come back here to test it live.")
    else:
        best_model_name = st.session_state.get("_best_model_name")
        model_keys = list(bundle["models"].keys())
        default_idx = model_keys.index(best_model_name) if best_model_name in model_keys else 0
        model_choice = st.selectbox("Model to use for prediction", model_keys, index=default_idx)

        if "_review_input" not in st.session_state:
            st.session_state["_review_input"] = (
                "This film blew me away — incredible performances, a gripping story, "
                "and a soundtrack I still hum today."
            )

        section("Write or paste a review")
        user_text = st.text_area("Your movie review:", key="_review_input", height=140)

        if st.button(" Analyze Sentiment", type="primary", width='stretch'):
            vectorizer = bundle["vectorizer"]
            model = bundle["models"][model_choice]
            cleaned = clean_text(user_text)
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]

            if hasattr(model, "predict_proba"):
                conf = model.predict_proba(vec)[0][pred]
            else:
                score = model.decision_function(vec)[0]
                conf = 1 / (1 + np.exp(-score)) if pred == 1 else 1 - 1 / (1 + np.exp(-score))

            if pred == 1:
                st.markdown(f"""
                <div class="verdict-positive">
                    <div class="verdict-title" style="color:{POSITIVE};"> Positive</div>
                    <div class="verdict-meta">Model: {model_choice} · Confidence: {conf*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-negative">
                    <div class="verdict-title" style="color:{NEGATIVE};"> Negative</div>
                    <div class="verdict-meta">Model: {model_choice} · Confidence: {conf*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=conf * 100,
                number={"suffix": "%", "font": {"color": TEXT_MAIN}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": TEXT_MUTED},
                    "bar": {"color": POSITIVE if pred == 1 else NEGATIVE},
                    "bgcolor": CARD,
                    "borderwidth": 0,
                },
                title={"text": "Confidence", "font": {"color": TEXT_MAIN}},
            ))
            fig.update_layout(template=PLOTLY_TEMPLATE, paper_bgcolor=BG, font_color=TEXT_MAIN, height=280, margin=dict(t=40, b=10))
            st.plotly_chart(fig, width='stretch')

            with st.expander("See the cleaned text fed into the model"):
                st.code(cleaned or "(no informative tokens found)")

        st.write("")
        section("Quick test samples", "Click any button to load a sample review.")
        samples = [
            "This movie was an absolute masterpiece, the acting was superb and the story kept me hooked!",
            "Waste of time. Terrible plot, bad acting, I want my two hours back.",
            "A charming, funny, and surprisingly touching film. I would watch it again in a heartbeat.",
            "Boring, predictable, and way too long. I nearly fell asleep halfway through.",
        ]

        def _load_sample(text):
            st.session_state["_review_input"] = text

        cols = st.columns(2)
        for i, s in enumerate(samples):
            cols[i % 2].button(
                s[:45] + "…", key=f"sample_{i}", width='stretch',
                on_click=_load_sample, args=(s,),
            )
