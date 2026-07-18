"""
salary_prediction_app.py
=========================
Salary Prediction AI — Neural Console (single-file edition)

Everything lives in this one file:
  1. Synthetic dataset generation   (fully offline, no downloads)
  2. Model training (RandomForestRegressor, scikit-learn)
  3. A futuristic Streamlit UI that runs the whole pipeline in memory

No external APIs, no network calls at inference time. On first launch the
app generates the dataset and trains the model in memory (cached with
Streamlit's cache decorators), so every prediction after that is instant.

Run it:
    pip install -r requirements.txt
    streamlit run salary_prediction_app.py

Deploy it:
    Push this file + requirements.txt to a public GitHub repo, then point
    Streamlit Community Cloud (share.streamlit.io) at this file.
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================================================
# 0. PAGE CONFIG
# ==========================================================================
st.set_page_config(
    page_title="Salary Prediction AI — Neural Console",
    page_icon="\U0001F4A0",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================================
# 1. THEME TOKENS (Neural Console palette)
# ==========================================================================
BG_DEEP = "#05060F"
BG_PANEL = "#0C0F22"
BG_PANEL_2 = "#11142B"
VIOLET = "#7C5CFF"
CYAN = "#33E6CC"
AMBER = "#FFB84D"
MAGENTA = "#EC5CC8"
TEXT_PRIMARY = "#EAEBF5"
TEXT_MUTED = "#8B8FB0"
BORDER = "rgba(124,92,255,0.25)"
PLOTLY_TEMPLATE = "plotly_dark"

RANDOM_SEED = 42
N_SAMPLES = 6000

EDUCATION_LEVELS = ["High School", "Bachelor's", "Master's", "PhD"]
EDUCATION_MULTIPLIER = {"High School": 1.0, "Bachelor's": 1.35, "Master's": 1.65, "PhD": 2.0}

JOB_TITLES = {
    "Software Engineer": 1.55,
    "Data Scientist": 1.70,
    "Data Analyst": 1.25,
    "Product Manager": 1.75,
    "Project Manager": 1.45,
    "UX Designer": 1.30,
    "DevOps Engineer": 1.60,
    "Marketing Manager": 1.35,
    "Sales Executive": 1.20,
    "HR Manager": 1.15,
    "Financial Analyst": 1.40,
    "Business Analyst": 1.30,
    "Machine Learning Engineer": 1.85,
    "IT Support Specialist": 1.00,
    "Operations Manager": 1.40,
}

GENDERS = ["Male", "Female", "Other"]
LOCATIONS = {"Metro City": 1.30, "Urban": 1.10, "Suburban": 0.95, "Rural": 0.80}
BASE_SALARY = 32000

CATEGORICAL_COLS = ["Gender", "Education Level", "Job Title", "Location"]
NUMERIC_COLS = ["Age", "Years of Experience"]
TARGET_COL = "Salary"


# ==========================================================================
# 2. DATA GENERATION  (cached — regenerated once per session)
# ==========================================================================
@st.cache_data(show_spinner=False)
def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_samples):
        age = int(np.clip(rng.normal(35, 9), 21, 65))
        education = rng.choice(EDUCATION_LEVELS, p=[0.15, 0.45, 0.30, 0.10])

        max_experience = max(age - 21, 0)
        experience = float(np.clip(rng.normal(max_experience * 0.55, 3), 0, max_experience))

        job_title = rng.choice(list(JOB_TITLES.keys()))
        gender = rng.choice(GENDERS, p=[0.49, 0.49, 0.02])
        location = rng.choice(list(LOCATIONS.keys()), p=[0.30, 0.35, 0.25, 0.10])

        edu_mult = EDUCATION_MULTIPLIER[education]
        job_mult = JOB_TITLES[job_title]
        loc_mult = LOCATIONS[location]

        experience_bonus = experience * 1800
        age_bonus = max(age - 21, 0) * 120
        noise = rng.normal(0, 4200)

        salary = (
            BASE_SALARY * edu_mult * job_mult * loc_mult
            + experience_bonus
            + age_bonus
            + noise
        )
        salary = float(np.clip(salary, 18000, 400000))

        rows.append({
            "Age": age,
            "Gender": gender,
            "Education Level": education,
            "Job Title": job_title,
            "Years of Experience": round(experience, 1),
            "Location": location,
            "Salary": round(salary, 2),
        })

    return pd.DataFrame(rows)


# ==========================================================================
# 3. MODEL TRAINING  (cached as a resource — trained once per session)
# ==========================================================================
@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = NUMERIC_COLS + [c + "_enc" for c in CATEGORICAL_COLS]
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=4,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = r2_score(y_test, preds)

    feature_importance = dict(
        sorted(zip(feature_cols, model.feature_importances_.tolist()), key=lambda x: x[1], reverse=True)
    )

    metadata = {
        "feature_cols": feature_cols,
        "categories": {col: encoders[col].classes_.tolist() for col in CATEGORICAL_COLS},
        "metrics": {"mae": mae, "rmse": rmse, "r2": r2},
        "feature_importance": feature_importance,
        "n_train_rows": len(df),
        "salary_min": float(df[TARGET_COL].min()),
        "salary_max": float(df[TARGET_COL].max()),
        "salary_mean": float(df[TARGET_COL].mean()),
        "salary_median": float(df[TARGET_COL].median()),
    }

    return model, encoders, metadata


def predict_salary(model, encoders, metadata, age, gender, education, job_title, experience, location):
    row = pd.DataFrame([{
        "Age": age, "Gender": gender, "Education Level": education,
        "Job Title": job_title, "Years of Experience": experience, "Location": location,
    }])
    for col in CATEGORICAL_COLS:
        row[col + "_enc"] = encoders[col].transform(row[col])

    X = row[metadata["feature_cols"]]
    pred = model.predict(X)[0]

    tree_preds = np.array([t.predict(X)[0] for t in model.estimators_])
    low, high = np.percentile(tree_preds, [10, 90])
    return float(pred), float(low), float(high)


# ==========================================================================
# 4. GLOBAL CSS
# ==========================================================================
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}

    .stApp {{
        background: radial-gradient(circle at 15% 0%, #141838 0%, {BG_DEEP} 45%),
                    radial-gradient(circle at 85% 100%, #1a1030 0%, {BG_DEEP} 55%),
                    {BG_DEEP};
        color: {TEXT_PRIMARY};
    }}

    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {BG_PANEL} 0%, {BG_DEEP} 100%);
        border-right: 1px solid {BORDER};
    }}

    #MainMenu, footer {{visibility: hidden;}}

    .nc-hero {{
        padding: 1.6rem 2rem; border-radius: 18px;
        background: linear-gradient(120deg, rgba(124,92,255,0.12), rgba(51,230,204,0.08));
        border: 1px solid {BORDER}; margin-bottom: 1.4rem; position: relative; overflow: hidden;
    }}
    .nc-hero::before {{
        content: ""; position: absolute; top: -60%; right: -10%; width: 320px; height: 320px;
        background: radial-gradient(circle, rgba(51,230,204,0.25), transparent 70%); filter: blur(10px);
    }}
    .nc-eyebrow {{
        font-family: 'JetBrains Mono', monospace; letter-spacing: 0.25em; font-size: 0.72rem;
        color: {CYAN}; text-transform: uppercase; margin-bottom: 0.4rem;
    }}
    .nc-title {{
        font-family: 'Orbitron', sans-serif; font-weight: 900; font-size: 2.1rem;
        background: linear-gradient(90deg, {TEXT_PRIMARY} 20%, {CYAN} 60%, {VIOLET} 100%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
        margin: 0; line-height: 1.15;
    }}
    .nc-subtitle {{ color: {TEXT_MUTED}; font-size: 0.95rem; margin-top: 0.5rem; max-width: 640px; }}
    .nc-status {{
        display: inline-flex; align-items: center; gap: 0.4rem; font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem; color: {CYAN}; border: 1px solid rgba(51,230,204,0.35);
        padding: 0.25rem 0.7rem; border-radius: 999px; margin-top: 0.8rem;
    }}
    .nc-dot {{
        width: 7px; height: 7px; border-radius: 50%; background: {CYAN}; box-shadow: 0 0 8px {CYAN};
        animation: pulse 1.6s ease-in-out infinite;
    }}
    @keyframes pulse {{ 0%, 100% {{ opacity: 1; transform: scale(1); }} 50% {{ opacity: 0.4; transform: scale(0.7); }} }}

    .nc-panel {{
        background: linear-gradient(160deg, {BG_PANEL_2} 0%, {BG_PANEL} 100%);
        border: 1px solid {BORDER}; border-radius: 16px; padding: 1.3rem 1.4rem; margin-bottom: 1rem;
    }}
    .nc-panel-title {{
        font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; letter-spacing: 0.12em;
        text-transform: uppercase; color: {TEXT_MUTED}; margin-bottom: 0.8rem;
    }}

    .orbit-wrap {{ display: flex; align-items: center; justify-content: center; padding: 1rem 0 0.4rem 0; }}
    .orbit-ring {{
        width: 230px; height: 230px; border-radius: 50%; display: flex; align-items: center;
        justify-content: center; position: relative;
        background: conic-gradient(from 0deg, {CYAN} 0%, {VIOLET} 50%, {MAGENTA} 75%, {CYAN} 100%);
        animation: spin 8s linear infinite;
    }}
    @keyframes spin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
    .orbit-core {{
        width: 196px; height: 196px; border-radius: 50%; background: {BG_PANEL};
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        animation: spin-reverse 8s linear infinite;
    }}
    @keyframes spin-reverse {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(-360deg); }} }}
    .orbit-value {{
        font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 1.65rem;
        color: {AMBER}; text-shadow: 0 0 18px rgba(255,184,77,0.45);
    }}
    .orbit-label {{
        font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; letter-spacing: 0.18em;
        color: {TEXT_MUTED}; text-transform: uppercase; margin-top: 0.35rem;
    }}

    .chip-row {{ display: flex; gap: 0.7rem; flex-wrap: wrap; }}
    .chip {{
        flex: 1; min-width: 130px; background: rgba(124,92,255,0.08); border: 1px solid {BORDER};
        border-radius: 12px; padding: 0.7rem 0.9rem;
    }}
    .chip-label {{
        font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.1em;
        color: {TEXT_MUTED}; text-transform: uppercase;
    }}
    .chip-value {{
        font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 700;
        color: {TEXT_PRIMARY}; margin-top: 0.15rem;
    }}

    .stButton > button {{
        background: linear-gradient(90deg, {VIOLET}, {CYAN}); color: #05060F; font-weight: 700;
        border: none; border-radius: 10px; padding: 0.65rem 1rem; letter-spacing: 0.03em;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    .stButton > button:hover {{
        transform: translateY(-1px); box-shadow: 0 6px 22px rgba(124,92,255,0.35); color: #05060F;
    }}

    .nc-footer {{
        text-align: center; color: {TEXT_MUTED}; font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem; letter-spacing: 0.08em; margin-top: 2rem; padding-top: 1rem;
        border-top: 1px solid {BORDER};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================================================
# 5. BUILD THE PIPELINE (in memory, cached)
# ==========================================================================
with st.spinner("Booting Neural Console — generating data and training model..."):
    dataset = generate_dataset()
    model, encoders, metadata = train_model(dataset)

categories = metadata["categories"]
metrics = metadata["metrics"]

# ==========================================================================
# 6. HERO HEADER
# ==========================================================================
st.markdown(
    f"""
    <div class="nc-hero">
        <div class="nc-eyebrow">Offline Inference Engine · scikit-learn RandomForest</div>
        <div class="nc-title">SALARY PREDICTION — NEURAL CONSOLE</div>
        <div class="nc-subtitle">
            Estimate fair-market compensation from role, experience, education and location —
            entirely on-device. Dataset + model are generated and trained in memory when this
            app starts. No external APIs, no network calls at inference time.
        </div>
        <div class="nc-status"><span class="nc-dot"></span>MODEL ONLINE · R&sup2; {metrics['r2']:.3f}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================================================
# 7. SIDEBAR — INPUT CONSOLE
# ==========================================================================
with st.sidebar:
    st.markdown('<div class="nc-panel-title">▍Input Console</div>', unsafe_allow_html=True)

    age = st.slider("Age", 21, 65, 30)
    gender = st.selectbox("Gender", categories["Gender"])
    education = st.selectbox("Education Level", categories["Education Level"])
    job_title = st.selectbox("Job Title", sorted(categories["Job Title"]))
    location = st.selectbox("Location Type", categories["Location"])
    experience = st.slider(
        "Years of Experience", 0.0, float(max(age - 21, 1)), min(5.0, float(max(age - 21, 1))), 0.5
    )

    st.markdown("---")
    predict_clicked = st.button("\u26A1 Run Prediction", use_container_width=True)
    st.caption("All computation runs locally in this session — nothing leaves your machine.")

# ==========================================================================
# 8. TABS
# ==========================================================================
tab_predict, tab_insights, tab_internals = st.tabs(
    ["\U0001F52E  Predict", "\U0001F4CA  Market Insights", "\U0001F9E0  Model Internals"]
)

# ---------------------- TAB 1: PREDICT ----------------------
with tab_predict:
    left, right = st.columns([1, 1.3], gap="large")

    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None

    if predict_clicked:
        with st.spinner("Running inference across 150 decision trees..."):
            pred, low, high = predict_salary(
                model, encoders, metadata, age, gender, education, job_title, experience, location
            )
        st.session_state.last_prediction = {
            "pred": pred, "low": low, "high": high,
            "age": age, "gender": gender, "education": education,
            "job_title": job_title, "experience": experience, "location": location,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        st.balloons()

    result = st.session_state.last_prediction

    with left:
        st.markdown('<div class="nc-panel">', unsafe_allow_html=True)
        st.markdown('<div class="nc-panel-title">▍Predicted Compensation</div>', unsafe_allow_html=True)

        if result is None:
            st.markdown(
                f"""
                <div class="orbit-wrap">
                    <div class="orbit-ring">
                        <div class="orbit-core">
                            <div class="orbit-value">— — —</div>
                            <div class="orbit-label">Awaiting Input</div>
                        </div>
                    </div>
                </div>
                <p style="text-align:center; color:{TEXT_MUTED}; font-size:0.85rem;">
                    Configure the profile in the sidebar, then run the prediction.
                </p>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="orbit-wrap">
                    <div class="orbit-ring">
                        <div class="orbit-core">
                            <div class="orbit-value">${result['pred']:,.0f}</div>
                            <div class="orbit-label">Estimated Annual Salary</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="chip-row">
                    <div class="chip">
                        <div class="chip-label">80% Range Low</div>
                        <div class="chip-value">${result['low']:,.0f}</div>
                    </div>
                    <div class="chip">
                        <div class="chip-label">80% Range High</div>
                        <div class="chip-value">${result['high']:,.0f}</div>
                    </div>
                    <div class="chip">
                        <div class="chip-label">vs. Dataset Median</div>
                        <div class="chip-value">{(result['pred'] / metadata['salary_median'] - 1) * 100:+.1f}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            report = (
                "SALARY PREDICTION AI — REPORT\n"
                f"Generated: {result['timestamp']}\n"
                "--------------------------------\n"
                f"Age: {result['age']}\n"
                f"Gender: {result['gender']}\n"
                f"Education Level: {result['education']}\n"
                f"Job Title: {result['job_title']}\n"
                f"Years of Experience: {result['experience']}\n"
                f"Location Type: {result['location']}\n"
                "--------------------------------\n"
                f"Predicted Salary: ${result['pred']:,.0f}\n"
                f"80% Confidence Range: ${result['low']:,.0f} - ${result['high']:,.0f}\n"
                f"Model R2 Score: {metrics['r2']:.3f}\n"
            )
            st.download_button(
                "\U0001F4E5 Download Report", data=report,
                file_name="salary_prediction_report.txt", use_container_width=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="nc-panel">', unsafe_allow_html=True)
        st.markdown('<div class="nc-panel-title">▍Where You Land</div>', unsafe_allow_html=True)

        if result is None:
            st.info("Run a prediction to see how it compares against the market distribution.")
        else:
            fig = px.histogram(
                dataset, x="Salary", nbins=50, template=PLOTLY_TEMPLATE,
                color_discrete_sequence=[VIOLET],
            )
            fig.add_vline(
                x=result["pred"], line_width=3, line_dash="dash", line_color=AMBER,
                annotation_text="You", annotation_font_color=AMBER,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=10, b=10), height=300,
                font=dict(family="Inter", color=TEXT_PRIMARY),
                xaxis_title="Salary ($)", yaxis_title="Count",
            )
            st.plotly_chart(fig, use_container_width=True)

            percentile = (dataset["Salary"] < result["pred"]).mean() * 100
            st.markdown(
                f"""
                <p style="color:{TEXT_MUTED}; font-size:0.85rem;">
                Your predicted salary is higher than approximately
                <b style="color:{CYAN};">{percentile:.0f}%</b> of records in the reference dataset
                ({metadata['n_train_rows']:,} profiles).
                </p>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------- TAB 2: MARKET INSIGHTS ----------------------
with tab_insights:
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown('<div class="nc-panel">', unsafe_allow_html=True)
        st.markdown('<div class="nc-panel-title">▍Average Salary by Job Title</div>', unsafe_allow_html=True)
        avg_by_job = dataset.groupby("Job Title")["Salary"].mean().sort_values(ascending=True).reset_index()
        fig = px.bar(
            avg_by_job, x="Salary", y="Job Title", orientation="h", template=PLOTLY_TEMPLATE,
            color="Salary", color_continuous_scale=[CYAN, VIOLET, MAGENTA],
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10), height=460,
            font=dict(family="Inter", color=TEXT_PRIMARY), coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="nc-panel">', unsafe_allow_html=True)
        st.markdown('<div class="nc-panel-title">▍Experience vs. Salary</div>', unsafe_allow_html=True)
        fig2 = px.scatter(
            dataset.sample(min(1200, len(dataset)), random_state=1),
            x="Years of Experience", y="Salary", color="Education Level", template=PLOTLY_TEMPLATE,
            color_discrete_sequence=[CYAN, VIOLET, MAGENTA, AMBER], opacity=0.65,
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10), height=460,
            font=dict(family="Inter", color=TEXT_PRIMARY), legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="nc-panel">', unsafe_allow_html=True)
    st.markdown('<div class="nc-panel-title">▍Salary by Education & Location</div>', unsafe_allow_html=True)
    pivot = dataset.pivot_table(values="Salary", index="Education Level", columns="Location", aggfunc="mean")
    fig3 = px.imshow(
        pivot, text_auto=".0f", template=PLOTLY_TEMPLATE,
        color_continuous_scale=[BG_PANEL_2, VIOLET, CYAN], aspect="auto",
    )
    fig3.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10), height=340,
        font=dict(family="Inter", color=TEXT_PRIMARY),
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------- TAB 3: MODEL INTERNALS ----------------------
with tab_internals:
    c1, c2 = st.columns([1, 1.4], gap="large")

    with c1:
        st.markdown('<div class="nc-panel">', unsafe_allow_html=True)
        st.markdown('<div class="nc-panel-title">▍Model Performance</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="chip-row" style="flex-direction:column;">
                <div class="chip">
                    <div class="chip-label">R² Score</div>
                    <div class="chip-value">{metrics['r2']:.3f}</div>
                </div>
                <div class="chip">
                    <div class="chip-label">Mean Absolute Error</div>
                    <div class="chip-value">${metrics['mae']:,.0f}</div>
                </div>
                <div class="chip">
                    <div class="chip-label">RMSE</div>
                    <div class="chip-value">${metrics['rmse']:,.0f}</div>
                </div>
                <div class="chip">
                    <div class="chip-label">Training Rows</div>
                    <div class="chip-value">{metadata['n_train_rows']:,}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="nc-panel">', unsafe_allow_html=True)
        st.markdown('<div class="nc-panel-title">▍Feature Importance</div>', unsafe_allow_html=True)
        fi = metadata["feature_importance"]
        fi_df = pd.DataFrame({"Feature": list(fi.keys()), "Importance": list(fi.values())})
        fi_df["Feature"] = fi_df["Feature"].str.replace("_enc", "", regex=False)
        fi_df = fi_df.sort_values("Importance", ascending=True)
        fig4 = px.bar(
            fi_df, x="Importance", y="Feature", orientation="h", template=PLOTLY_TEMPLATE,
            color="Importance", color_continuous_scale=[BG_PANEL_2, CYAN, AMBER],
        )
        fig4.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10), height=320,
            font=dict(family="Inter", color=TEXT_PRIMARY), coloraxis_showscale=False,
        )
        st.plotly_chart(fig4, use_container_width=True)
        st.caption(
            "RandomForestRegressor · 150 trees · trained in memory on a synthetic, "
            "realistic salary dataset generated at startup — fully offline."
        )
        st.markdown("</div>", unsafe_allow_html=True)

# ==========================================================================
# 9. FOOTER
# ==========================================================================
st.markdown(
    """
    <div class="nc-footer">
        SALARY PREDICTION AI · NEURAL CONSOLE · 100% OFFLINE INFERENCE · SINGLE-FILE EDITION
    </div>
    """,
    unsafe_allow_html=True,
)
