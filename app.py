"""
Groundwater Quality Classification — Streamlit App
Mirrors the full pipeline from 230107080.ipynb
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Groundwater Quality Classifier",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .stApp {
        background: #0d1117;
        color: #c9d1d9;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #161b22;
        border-right: 1px solid #21262d;
    }

    /* Main header */
    .main-header {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2rem;
        font-weight: 600;
        color: #58a6ff;
        letter-spacing: -0.02em;
        margin-bottom: 0;
        line-height: 1.1;
    }
    .main-sub {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        color: #8b949e;
        margin-top: 4px;
        margin-bottom: 2rem;
    }

    /* Section headers */
    .section-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #3fb950;
        border-bottom: 1px solid #21262d;
        padding-bottom: 6px;
        margin-bottom: 16px;
        margin-top: 32px;
    }

    /* Metric cards */
    .metric-row {
        display: flex;
        gap: 12px;
        margin-bottom: 20px;
    }
    .metric-card {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 16px 20px;
        flex: 1;
    }
    .metric-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }
    .metric-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.6rem;
        font-weight: 600;
        color: #58a6ff;
    }
    .metric-value.green { color: #3fb950; }
    .metric-value.yellow { color: #d29922; }

    /* Accuracy badge */
    .acc-best {
        display: inline-block;
        background: #0d4a1a;
        color: #3fb950;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 4px;
        border: 1px solid #238636;
    }

    /* Info box */
    .info-box {
        background: #0c2d6b;
        border: 1px solid #1f6feb;
        border-radius: 8px;
        padding: 14px 18px;
        color: #79c0ff;
        font-size: 0.85rem;
        margin-bottom: 16px;
    }

    /* Warning box */
    .warn-box {
        background: #2d1f00;
        border: 1px solid #9e6a03;
        border-radius: 8px;
        padding: 14px 18px;
        color: #f0883e;
        font-size: 0.85rem;
        margin-bottom: 16px;
    }

    /* Dataframe tweaks */
    .stDataFrame { border: 1px solid #21262d; border-radius: 8px; }

    /* Buttons */
    .stButton > button {
        background: #238636;
        color: #ffffff;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        border: 1px solid #2ea043;
        border-radius: 6px;
        padding: 10px 20px;
        font-weight: 600;
        transition: background 0.15s;
    }
    .stButton > button:hover {
        background: #2ea043;
        border-color: #3fb950;
    }

    /* File uploader */
    .stFileUploader {
        border: 1px dashed #30363d;
        border-radius: 8px;
        padding: 8px;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

def mpl_fig_to_st(fig):
    """Render a matplotlib figure in Streamlit."""
    st.pyplot(fig)
    plt.close(fig)

DROP_ID_COLS = ['sno', 'village', 'mandal', 'district', 'season']
EWQI_FEATURE_DROP = ['lat_gis', 'long_gis', 'gwl', 'sno', 'district',
                     'mandal', 'village', 'season', 'Classification', 'Classification.1']
EWQI_WEIGHTS = {
    'pH': 0.20, 'E.C': 0.15, 'TDS': 0.15, 'CO3': 0.05, 'HCO3': 0.05,
    'Cl': 0.15, 'F': 0.10, 'NO3': 0.10, 'SO4': 0.10, 'Na': 0.05,
    'K': 0.05, 'Ca': 0.05, 'Mg': 0.05, 'T.H': 0.05, 'SAR': 0.05,
    'RSC meq / L': 0.05,
}

GRID_SPACES = {
    'KNN': {
        'model__n_neighbors': [3, 5, 7, 9, 11],
        'model__weights': ['uniform', 'distance'],
        'model__metric': ['euclidean', 'manhattan'],
    },
    'Softmax Regression': {
        'model__C': [0.01, 0.1, 1, 10, 50],
        'model__solver': ['lbfgs', 'newton-cg', 'saga'],
    },
    'Decision Tree': {
        'model__criterion': ['gini', 'entropy', 'log_loss'],
        'model__max_depth': [None, 5, 10, 20, 30],
        'model__min_samples_split': [2, 5, 10],
        'model__min_samples_leaf': [1, 2, 4],
    },
    'Random Forest': {
        'model__n_estimators': [100, 200, 300],
        'model__criterion': ['gini', 'entropy'],
        'model__max_depth': [None, 10, 20],
        'model__min_samples_split': [2, 5, 10],
        'model__min_samples_leaf': [1, 2, 4],
        'model__max_features': ['sqrt', 'log2'],
    },
    'Naive Bayes': {'model__var_smoothing': np.logspace(-12, -7, 20)},
    'Multiclass SVM': {
        'model__C': [0.1, 1, 10, 50],
        'model__kernel': ['linear', 'rbf', 'poly'],
        'model__gamma': ['scale', 'auto'],
    },
}

RANDOM_SPACES = {
    'KNN': {
        'model__n_neighbors': list(range(2, 31)),
        'model__weights': ['uniform', 'distance'],
        'model__metric': ['euclidean', 'manhattan', 'minkowski'],
    },
    'Softmax Regression': {
        'model__C': np.logspace(-3, 2, 30).tolist(),
        'model__solver': ['lbfgs', 'newton-cg', 'saga'],
    },
    'Decision Tree': {
        'model__criterion': ['gini', 'entropy', 'log_loss'],
        'model__max_depth': [None] + list(range(3, 41)),
        'model__min_samples_split': list(range(2, 21)),
        'model__min_samples_leaf': list(range(1, 11)),
    },
    'Random Forest': {
        'model__n_estimators': list(range(100, 401, 50)),
        'model__criterion': ['gini', 'entropy'],
        'model__max_depth': [None] + list(range(5, 41, 5)),
        'model__min_samples_split': list(range(2, 21)),
        'model__min_samples_leaf': list(range(1, 11)),
        'model__max_features': ['sqrt', 'log2', None],
    },
    'Naive Bayes': {'model__var_smoothing': np.logspace(-12, -6, 100).tolist()},
    'Multiclass SVM': {
        'model__C': np.logspace(-2, 2, 30).tolist(),
        'model__kernel': ['linear', 'rbf', 'poly', 'sigmoid'],
        'model__gamma': ['scale', 'auto'],
        'model__degree': [2, 3, 4],
    },
}

def build_models():
    return {
        'KNN': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', KNeighborsClassifier()),
        ]),
        'Softmax Regression': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(max_iter=3000, random_state=42)),
        ]),
        'Decision Tree': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', DecisionTreeClassifier(random_state=42)),
        ]),
        'Random Forest': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', RandomForestClassifier(random_state=42)),
        ]),
        'Naive Bayes': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', GaussianNB()),
        ]),
        'Multiclass SVM': Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('model', SVC(kernel='rbf', decision_function_shape='ovr', random_state=42)),
        ]),
    }

def set_dark_style():
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#8b949e",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "text.color": "#c9d1d9",
        "grid.color": "#21262d",
        "font.family": "monospace",
    })

set_dark_style()

# ──────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────
for key in ['df', 'X_train', 'X_test', 'y_train', 'y_test',
            'trained_models', 'predictions', 'results_df',
            'class_names', 'label_encoder', 'X_cols',
            'best_model_name', 'best_model',
            'grid_result', 'random_result', 'final_model',
            'tuning_done', 'training_done']:
    if key not in st.session_state:
        st.session_state[key] = None

for key in ['tuning_done', 'training_done']:
    if st.session_state[key] is None:
        st.session_state[key] = False

# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 💧 GW Classifier")
    st.markdown("<div style='height:1px;background:#21262d;margin:8px 0 16px'></div>",
                unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload dataset CSV",
        type=["csv"],
        help="Upload ground_water_quality_2018_post.csv or any compatible CSV",
    )

    st.markdown("<div style='height:1px;background:#21262d;margin:16px 0'></div>",
                unsafe_allow_html=True)

    st.markdown("**Navigation**")
    page = st.radio(
        "",
        ["📊 EDA", "🌊 EWQI", "🤖 Model Training", "⚙️ Hyperparameter Tuning",
         "🏆 Final Model", "🔮 Predict"],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height:1px;background:#21262d;margin:16px 0'></div>",
                unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.7rem;color:#8b949e;font-family:monospace'>"
        "CL653 · Sujal Navandher<br>230107080</div>",
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────
# MAIN HEADER
# ──────────────────────────────────────────────
st.markdown('<div class="main-header">Groundwater Quality Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="main-sub">Telangana CGWB Post-Monsoon 2018 · Multiclass ML Pipeline</div>',
    unsafe_allow_html=True,
)

if uploaded is None:
    st.markdown("""
    <div class="info-box">
    Upload <b>ground_water_quality_2018_post.csv</b> using the sidebar to get started.
    The app will run the full pipeline: EDA → EWQI → 6-model comparison → hyperparameter tuning → final prediction.
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ──────────────────────────────────────────────
# LOAD & PREPROCESS DATA (cached)
# ──────────────────────────────────────────────
df_raw = load_data(uploaded)

@st.cache_data
def preprocess(df_raw):
    df = df_raw.copy()
    df_copy = df_raw.copy()

    # Drop ID columns
    drop_existing = [c for c in DROP_ID_COLS if c in df.columns]
    df.drop(columns=drop_existing, inplace=True)

    # Fill missing numeric values
    df = df.fillna(df.mean(numeric_only=True))

    # Feature / target split
    target_col = 'Classification'
    feature_drop = [target_col]
    if 'Classification.1' in df.columns:
        feature_drop.append('Classification.1')

    X = df.drop(columns=feature_drop).copy()
    X = X.apply(pd.to_numeric, errors='coerce')
    y_raw = df[target_col].astype(str)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = le.classes_

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return df, df_copy, X, y, X_train, X_test, y_train, y_test, le, class_names

df, df_copy, X, y, X_train, X_test, y_train, y_test, le, class_names = preprocess(df_raw)

# ══════════════════════════════════════════════
# PAGE: EDA
# ══════════════════════════════════════════════
if page == "📊 EDA":
    st.markdown('<div class="section-label">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    # Stats row
    n_rows, n_cols = df_raw.shape
    n_nulls = int(df_raw.isnull().sum().sum())
    n_dups = int(df_raw.duplicated().sum())
    n_classes = int(df_raw['Classification'].nunique()) if 'Classification' in df_raw.columns else "—"

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-label">Rows</div>
            <div class="metric-value">{n_rows}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Columns</div>
            <div class="metric-value">{n_cols}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Missing values</div>
            <div class="metric-value {'yellow' if n_nulls > 0 else 'green'}">{n_nulls}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Duplicates</div>
            <div class="metric-value {'yellow' if n_dups > 0 else 'green'}">{n_dups}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Quality classes</div>
            <div class="metric-value">{n_classes}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Raw data preview
    with st.expander("Raw dataset preview", expanded=False):
        st.dataframe(df_raw.head(20), use_container_width=True)

    # Descriptive stats
    with st.expander("Descriptive statistics", expanded=False):
        st.dataframe(df_raw.describe(), use_container_width=True)

    # Missing values per column
    null_counts = df_raw.isnull().sum()
    null_counts = null_counts[null_counts > 0]
    if len(null_counts) > 0:
        st.markdown('<div class="section-label">Missing values by column</div>', unsafe_allow_html=True)
        st.dataframe(null_counts.rename("null count").to_frame(), use_container_width=True)
    else:
        st.markdown('<div class="info-box">No missing values found in the dataset.</div>',
                    unsafe_allow_html=True)

    # Class distribution
    st.markdown('<div class="section-label">Target class distribution</div>', unsafe_allow_html=True)
    if 'Classification' in df_raw.columns:
        class_dist = df_raw['Classification'].value_counts().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(12, 4))
        bars = ax.bar(class_dist.index.astype(str), class_dist.values, color='#58a6ff', alpha=0.85, width=0.6)
        ax.set_xlabel("Classification", labelpad=8)
        ax.set_ylabel("Count", labelpad=8)
        ax.set_title("Target Class Distribution", pad=12, color="#c9d1d9", fontsize=13)
        plt.xticks(rotation=45, ha='right', fontsize=8)
        for bar, val in zip(bars, class_dist.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(val), ha='center', va='bottom', fontsize=8, color='#8b949e')
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        mpl_fig_to_st(fig)

    # Correlation heatmap
    st.markdown('<div class="section-label">Correlation heatmap</div>', unsafe_allow_html=True)
    drop_for_corr = [c for c in EWQI_FEATURE_DROP if c in df_raw.columns]
    corr_df = df_raw.drop(columns=drop_for_corr, errors='ignore').select_dtypes(include='number')
    if not corr_df.empty:
        corr = corr_df.corr()
        fig, ax = plt.subplots(figsize=(14, 12))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlBu_r",
            ax=ax, annot_kws={"size": 7}, linewidths=0.3, linecolor="#21262d",
            cbar_kws={"shrink": 0.6},
        )
        ax.set_title("Feature Correlation Matrix", pad=14, color="#c9d1d9", fontsize=13)
        plt.tight_layout()
        mpl_fig_to_st(fig)

# ══════════════════════════════════════════════
# PAGE: EWQI
# ══════════════════════════════════════════════
elif page == "🌊 EWQI":
    st.markdown('<div class="section-label">Entropy-Based Water Quality Index</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    EWQI is a physics-informed water quality score computed from 16 hydrochemical parameters.
    Each parameter is min-max normalised, multiplied by its expert-assigned weight, summed, and scaled ×100.
    Categories: <b>Excellent</b> (0–25) · <b>Good</b> (25–50) · <b>Medium</b> (50–100) · <b>Poor</b> (100–150) · <b>Extremely Poor</b> (&gt;150)
    </div>
    """, unsafe_allow_html=True)

    @st.cache_data
    def compute_ewqi(df_copy):
        drop_cols = [c for c in EWQI_FEATURE_DROP if c in df_copy.columns]
        dataset_ewqi = df_copy.drop(columns=drop_cols, errors='ignore').copy()
        dataset_ewqi = dataset_ewqi.apply(pd.to_numeric, errors='coerce')
        max_v = dataset_ewqi.max()
        min_v = dataset_ewqi.min()
        norm = (dataset_ewqi - min_v) / (max_v - min_v)
        available_w = {k: v for k, v in EWQI_WEIGHTS.items() if k in norm.columns}
        weighted = norm[list(available_w.keys())] * pd.Series(available_w)
        dataset_ewqi['EWQI'] = weighted.sum(axis=1) * 100
        return dataset_ewqi

    ewqi_df = compute_ewqi(df_copy)

    categories = [(0, 25), (25, 50), (50, 100), (100, 150), (150, float('inf'))]
    labels = ['Excellent', 'Good', 'Medium', 'Poor', 'Extremely Poor']
    colors = ['#3fb950', '#58a6ff', '#d29922', '#f0883e', '#f85149']

    counts = []
    for lo, hi in categories:
        n = ((ewqi_df['EWQI'] >= lo) & (ewqi_df['EWQI'] < hi)).sum()
        counts.append(int(n))

    # Metrics
    st.markdown(f"""
    <div class="metric-row">
        {''.join(f'<div class="metric-card"><div class="metric-label">{lab}</div><div class="metric-value">{cnt}</div></div>'
                 for lab, cnt in zip(labels, counts))}
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(labels, counts, color=colors, alpha=0.9, width=0.55)
        ax.set_xlabel("EWQI Category", labelpad=8)
        ax.set_ylabel("Sample Count", labelpad=8)
        ax.set_title("EWQI Distribution", pad=12, color="#c9d1d9", fontsize=12)
        for bar, val in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(val), ha='center', va='bottom', fontsize=9, color='#c9d1d9')
        ax.spines[['top', 'right']].set_visible(False)
        plt.xticks(rotation=25, ha='right', fontsize=9)
        plt.tight_layout()
        mpl_fig_to_st(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 5))
        wedges, texts, autotexts = ax.pie(
            counts, labels=labels, autopct='%1.1f%%',
            colors=colors, startangle=140,
            wedgeprops={'linewidth': 1.2, 'edgecolor': '#0d1117'},
            textprops={'color': '#c9d1d9', 'fontsize': 9},
        )
        for at in autotexts:
            at.set_fontsize(8)
            at.set_color('#0d1117')
        ax.set_title("EWQI Breakdown", pad=12, color="#c9d1d9", fontsize=12)
        plt.tight_layout()
        mpl_fig_to_st(fig)

    # EWQI histogram
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.hist(ewqi_df['EWQI'].dropna(), bins=40, color='#58a6ff', alpha=0.8, edgecolor='#0d1117')
    for (lo, hi), color in zip(categories, colors):
        ax.axvspan(lo, min(hi, ewqi_df['EWQI'].max() + 5), alpha=0.08, color=color)
    ax.set_xlabel("EWQI Score")
    ax.set_ylabel("Frequency")
    ax.set_title("EWQI Score Histogram", pad=12, color="#c9d1d9", fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    mpl_fig_to_st(fig)

    with st.expander("Weight table used for EWQI"):
        w_df = pd.DataFrame.from_dict(EWQI_WEIGHTS, orient='index', columns=['Weight'])
        st.dataframe(w_df, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE: MODEL TRAINING
# ══════════════════════════════════════════════
elif page == "🤖 Model Training":
    st.markdown('<div class="section-label">Baseline Model Comparison</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    Trains all 6 classifiers on an 80/20 split (random_state=42).
    Each model runs in a scikit-learn Pipeline with median imputation and (where needed) StandardScaler.
    </div>
    """, unsafe_allow_html=True)

    # Dataset split info
    c1, c2, c3 = st.columns(3)
    c1.metric("Train samples", len(X_train))
    c2.metric("Test samples", len(X_test))
    c3.metric("Feature count", X.shape[1])

    if st.button("▶  Train all 6 models"):
        models = build_models()
        results, trained_models, predictions = [], {}, {}
        all_label_ids = list(range(len(class_names)))

        prog = st.progress(0, text="Training models…")
        status = st.empty()

        for i, (name, model) in enumerate(models.items()):
            status.markdown(f"Training **{name}**…")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            results.append({'Model': name, 'Accuracy': acc})
            trained_models[name] = model
            predictions[name] = y_pred
            prog.progress((i + 1) / len(models), text=f"Done: {name}")

        prog.empty()
        status.empty()

        results_df = (pd.DataFrame(results)
                      .sort_values('Accuracy', ascending=False)
                      .reset_index(drop=True))

        st.session_state.trained_models = trained_models
        st.session_state.predictions = predictions
        st.session_state.results_df = results_df
        st.session_state.class_names = class_names
        st.session_state.label_encoder = le
        st.session_state.X_cols = X.columns.tolist()
        best_name = results_df.loc[0, 'Model']
        st.session_state.best_model_name = best_name
        st.session_state.best_model = trained_models[best_name]
        st.session_state.training_done = True

    if st.session_state.training_done and st.session_state.results_df is not None:
        results_df = st.session_state.results_df
        trained_models = st.session_state.trained_models
        predictions = st.session_state.predictions
        all_label_ids = list(range(len(class_names)))

        st.markdown('<div class="section-label">Accuracy comparison</div>', unsafe_allow_html=True)

        # Bar chart
        fig, ax = plt.subplots(figsize=(10, 4))
        clrs = ['#3fb950' if i == 0 else '#58a6ff' for i in range(len(results_df))]
        bars = ax.barh(results_df['Model'][::-1], results_df['Accuracy'][::-1],
                       color=clrs[::-1], alpha=0.9, height=0.55)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Accuracy")
        ax.set_title("Baseline Model Accuracies", pad=12, color="#c9d1d9", fontsize=12)
        for bar, val in zip(bars, results_df['Accuracy'][::-1]):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', va='center', fontsize=9, color='#c9d1d9')
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        mpl_fig_to_st(fig)

        # Table
        display_df = results_df.copy()
        display_df['Accuracy'] = display_df['Accuracy'].map(lambda x: f"{x:.4f}")
        display_df.index = display_df.index + 1
        display_df.insert(0, 'Rank', display_df.index)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Best model confusion matrix
        st.markdown('<div class="section-label">Best baseline model — confusion matrix</div>',
                    unsafe_allow_html=True)
        best_name = st.session_state.best_model_name
        best_pred = predictions[best_name]

        st.markdown(f"**Best model: {best_name}** &nbsp;"
                    f"<span class='acc-best'>{results_df.loc[0,'Accuracy']:.4f}</span>",
                    unsafe_allow_html=True)

        cm = confusion_matrix(y_test, best_pred, labels=all_label_ids)
        fig, ax = plt.subplots(figsize=(10, 8))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax, cmap='Blues', xticks_rotation=45, colorbar=False)
        ax.set_title(f'Confusion Matrix — {best_name}', pad=12, color="#c9d1d9", fontsize=12)
        plt.tight_layout()
        mpl_fig_to_st(fig)

        # Per-model classification reports
        st.markdown('<div class="section-label">Classification reports</div>', unsafe_allow_html=True)
        selected = st.selectbox("Select model", list(trained_models.keys()))
        report = classification_report(
            y_test, predictions[selected],
            labels=all_label_ids, target_names=class_names,
            zero_division=0, output_dict=True,
        )
        report_df = pd.DataFrame(report).T
        st.dataframe(report_df.style.format("{:.3f}", na_rep="—"), use_container_width=True)

# ══════════════════════════════════════════════
# PAGE: HYPERPARAMETER TUNING
# ══════════════════════════════════════════════
elif page == "⚙️ Hyperparameter Tuning":
    st.markdown('<div class="section-label">Hyperparameter Tuning</div>', unsafe_allow_html=True)

    if not st.session_state.training_done:
        st.markdown('<div class="warn-box">Train the models first on the <b>Model Training</b> page.</div>',
                    unsafe_allow_html=True)
        st.stop()

    best_name = st.session_state.best_model_name
    best_model = st.session_state.best_model
    all_label_ids = list(range(len(class_names)))

    st.markdown(f"""
    <div class="info-box">
    Running <b>GridSearchCV</b> and <b>RandomizedSearchCV</b> on the best baseline model:
    <b>{best_name}</b>. Both use 5-fold cross-validation.
    GridSearch exhausts the defined grid; RandomizedSearch runs 30 iterations.
    </div>
    """, unsafe_allow_html=True)

    if best_name not in GRID_SPACES:
        st.warning(f"No hyperparameter space defined for {best_name}.")
        st.stop()

    if st.button("▶  Run hyperparameter tuning"):
        prog = st.progress(0, text="Running GridSearchCV…")

        grid_search = GridSearchCV(
            estimator=best_model,
            param_grid=GRID_SPACES[best_name],
            scoring='accuracy', cv=5, n_jobs=-1,
        )
        grid_search.fit(X_train, y_train)
        prog.progress(50, text="GridSearch done. Running RandomizedSearchCV…")

        random_search = RandomizedSearchCV(
            estimator=best_model,
            param_distributions=RANDOM_SPACES[best_name],
            n_iter=30, scoring='accuracy', cv=5,
            random_state=42, n_jobs=-1,
        )
        random_search.fit(X_train, y_train)
        prog.progress(100, text="Done.")
        prog.empty()

        best_grid_model = grid_search.best_estimator_
        y_pred_grid = best_grid_model.predict(X_test)
        grid_acc = accuracy_score(y_test, y_pred_grid)

        best_random_model = random_search.best_estimator_
        y_pred_random = best_random_model.predict(X_test)
        random_acc = accuracy_score(y_test, y_pred_random)

        baseline_acc = float(st.session_state.results_df.loc[0, 'Accuracy'])

        final_model = best_grid_model if grid_acc >= random_acc else best_random_model
        final_pred = final_model.predict(X_test)

        st.session_state.grid_result = {
            'model': best_grid_model, 'pred': y_pred_grid,
            'acc': grid_acc, 'params': grid_search.best_params_,
            'cv_score': grid_search.best_score_,
        }
        st.session_state.random_result = {
            'model': best_random_model, 'pred': y_pred_random,
            'acc': random_acc, 'params': random_search.best_params_,
            'cv_score': random_search.best_score_,
        }
        st.session_state.final_model = final_model
        st.session_state.tuning_done = True

    if st.session_state.tuning_done:
        gr = st.session_state.grid_result
        rr = st.session_state.random_result
        baseline_acc = float(st.session_state.results_df.loc[0, 'Accuracy'])

        st.markdown('<div class="section-label">Tuning results</div>', unsafe_allow_html=True)

        comparison = pd.DataFrame([
            {'Stage': 'Baseline', 'Accuracy': baseline_acc},
            {'Stage': 'GridSearch Tuned', 'Accuracy': gr['acc']},
            {'Stage': 'RandomizedSearch Tuned', 'Accuracy': rr['acc']},
        ]).sort_values('Accuracy', ascending=False).reset_index(drop=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Baseline accuracy", f"{baseline_acc:.4f}")
        c2.metric("GridSearch accuracy", f"{gr['acc']:.4f}",
                  delta=f"{gr['acc'] - baseline_acc:+.4f}")
        c3.metric("RandomSearch accuracy", f"{rr['acc']:.4f}",
                  delta=f"{rr['acc'] - baseline_acc:+.4f}")

        # Chart
        fig, ax = plt.subplots(figsize=(8, 3.5))
        colors = ['#8b949e', '#58a6ff', '#d29922']
        bars = ax.bar(comparison['Stage'], comparison['Accuracy'],
                      color=colors, alpha=0.9, width=0.5)
        ax.set_ylim(max(0, min(comparison['Accuracy']) - 0.05), 1.0)
        for bar, val in zip(bars, comparison['Accuracy']):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9, color='#c9d1d9')
        ax.set_title("Accuracy: Baseline vs Tuned", pad=12, color="#c9d1d9", fontsize=12)
        ax.spines[['top', 'right']].set_visible(False)
        plt.xticks(fontsize=9)
        plt.tight_layout()
        mpl_fig_to_st(fig)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**GridSearchCV — best params**")
            st.json(gr['params'])
            st.caption(f"Best CV score: {gr['cv_score']:.4f}")
        with col2:
            st.markdown("**RandomizedSearchCV — best params**")
            st.json(rr['params'])
            st.caption(f"Best CV score: {rr['cv_score']:.4f}")

# ══════════════════════════════════════════════
# PAGE: FINAL MODEL
# ══════════════════════════════════════════════
elif page == "🏆 Final Model":
    st.markdown('<div class="section-label">Final Tuned Model</div>', unsafe_allow_html=True)

    if not st.session_state.tuning_done:
        st.markdown('<div class="warn-box">Run hyperparameter tuning first on the <b>Hyperparameter Tuning</b> page.</div>',
                    unsafe_allow_html=True)
        st.stop()

    final_model = st.session_state.final_model
    all_label_ids = list(range(len(class_names)))
    final_pred = final_model.predict(X_test)
    final_acc = accuracy_score(y_test, final_pred)

    gr_acc = st.session_state.grid_result['acc']
    rr_acc = st.session_state.random_result['acc']
    winner = "GridSearch" if gr_acc >= rr_acc else "RandomizedSearch"

    st.markdown(f"""
    <div class="info-box">
    Final model selected from: <b>{winner}</b> (higher test accuracy).
    <br>Best model: <b>{st.session_state.best_model_name}</b> with tuned hyperparameters.
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.metric("Final test accuracy", f"{final_acc:.4f}")
    c2.metric("Tuning strategy", winner)

    # Final confusion matrix
    st.markdown('<div class="section-label">Confusion matrix — final model</div>', unsafe_allow_html=True)
    cm = confusion_matrix(y_test, final_pred, labels=all_label_ids)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap='Greens', xticks_rotation=45, colorbar=False)
    ax.set_title('Confusion Matrix — Final Tuned Model', pad=12, color="#c9d1d9", fontsize=12)
    plt.tight_layout()
    mpl_fig_to_st(fig)

    # Classification report
    st.markdown('<div class="section-label">Classification report</div>', unsafe_allow_html=True)
    report = classification_report(
        y_test, final_pred,
        labels=all_label_ids, target_names=class_names,
        zero_division=0, output_dict=True,
    )
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.style.format("{:.3f}", na_rep="—"), use_container_width=True)

    # Decision tree plot (if applicable)
    estimator = final_model.named_steps.get('model') if hasattr(final_model, 'named_steps') else None
    if isinstance(estimator, DecisionTreeClassifier):
        st.markdown('<div class="section-label">Decision tree structure</div>', unsafe_allow_html=True)
        max_depth_plot = st.slider("Max depth to display", 2, 6, 3)
        fig, ax = plt.subplots(figsize=(22, 10))
        plot_tree(
            estimator, feature_names=X.columns.tolist(),
            class_names=class_names.tolist(),
            filled=True, rounded=True, fontsize=7,
            max_depth=max_depth_plot, ax=ax,
        )
        ax.set_title('Decision Tree Structure — Final Model', pad=12, color="#c9d1d9", fontsize=12)
        plt.tight_layout()
        mpl_fig_to_st(fig)

    # Pipeline summary
    with st.expander("Final model pipeline details"):
        st.text(str(final_model))

# ══════════════════════════════════════════════
# PAGE: PREDICT
# ══════════════════════════════════════════════
elif page == "🔮 Predict":
    st.markdown('<div class="section-label">Single-sample prediction</div>', unsafe_allow_html=True)

    model_to_use = st.session_state.final_model or (
        st.session_state.best_model if st.session_state.training_done else None
    )

    if model_to_use is None:
        st.markdown('<div class="warn-box">Train at least one model before predicting.</div>',
                    unsafe_allow_html=True)
        st.stop()

    which = "Final tuned model" if st.session_state.tuning_done else "Best baseline model"
    st.markdown(f'<div class="info-box">Using: <b>{which}</b></div>', unsafe_allow_html=True)

    feature_cols = X.columns.tolist()
    col_defaults = X.median().to_dict()

    st.markdown("Enter parameter values (defaults are dataset medians):")

    cols_per_row = 4
    input_vals = {}
    rows = [feature_cols[i:i + cols_per_row] for i in range(0, len(feature_cols), cols_per_row)]

    for row in rows:
        cols = st.columns(len(row))
        for col, feat in zip(cols, row):
            with col:
                input_vals[feat] = st.number_input(
                    feat,
                    value=float(round(col_defaults.get(feat, 0.0), 4)),
                    format="%.4f",
                    key=f"inp_{feat}",
                )

    if st.button("🔮  Predict water quality"):
        input_df = pd.DataFrame([input_vals])
        pred_encoded = model_to_use.predict(input_df)[0]
        pred_label = class_names[pred_encoded]

        # Probability if available
        proba_text = ""
        if hasattr(model_to_use, 'predict_proba'):
            try:
                proba = model_to_use.predict_proba(input_df)[0]
                confidence = proba.max() * 100
                proba_text = f"Confidence: **{confidence:.1f}%**"
            except Exception:
                pass

        st.markdown(f"""
        <div style="background:#0d4a1a;border:1px solid #238636;border-radius:10px;
                    padding:24px 28px;margin-top:16px;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;
                        color:#3fb950;text-transform:uppercase;letter-spacing:0.15em;
                        margin-bottom:6px;">Predicted classification</div>
            <div style="font-family:'IBM Plex Mono',monospace;font-size:2.2rem;
                        font-weight:600;color:#ffffff;">{pred_label}</div>
            <div style="font-family:'IBM Plex Sans',sans-serif;font-size:0.85rem;
                        color:#8b949e;margin-top:6px;">{proba_text}</div>
        </div>
        """, unsafe_allow_html=True)

        if hasattr(model_to_use, 'predict_proba'):
            try:
                proba = model_to_use.predict_proba(input_df)[0]
                st.markdown('<div class="section-label" style="margin-top:24px">Class probabilities</div>',
                            unsafe_allow_html=True)
                proba_df = pd.DataFrame({
                    'Class': class_names,
                    'Probability': proba,
                }).sort_values('Probability', ascending=False).reset_index(drop=True)

                fig, ax = plt.subplots(figsize=(10, 4))
                bar_colors = ['#3fb950' if c == pred_label else '#58a6ff'
                              for c in proba_df['Class']]
                ax.bar(proba_df['Class'], proba_df['Probability'],
                       color=bar_colors, alpha=0.9, width=0.6)
                ax.set_ylim(0, 1)
                ax.set_ylabel("Probability")
                ax.set_title("Predicted Class Probabilities", pad=12, color="#c9d1d9", fontsize=12)
                ax.spines[['top', 'right']].set_visible(False)
                plt.xticks(rotation=35, ha='right', fontsize=8)
                plt.tight_layout()
                mpl_fig_to_st(fig)
            except Exception:
                pass
