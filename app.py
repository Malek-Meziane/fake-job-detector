import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from scipy.sparse import hstack, csr_matrix
from src.preprocessor import clean_text
from src.features import build_features, extract_red_flags
from src.explainer import explain_prediction, get_red_flag_report

st.set_page_config(
    page_title="Fake Job Detector",
    page_icon="🔍",
    layout="wide"
)

st.title("Fake Job Posting Detector")
st.caption("Paste any job description to detect if it is real, fake or suspicious")

# ── Load models ───────────────────────────────────────────
@st.cache_resource
def load_models():
    model = joblib.load("outputs/best_model.pkl")
    vectorizer = joblib.load("outputs/tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_models()
    st.sidebar.success("Models loaded successfully")
except FileNotFoundError:
    st.error("Model files not found. Please train the model first.")
    st.stop()

# ── Sidebar settings ──────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    threshold_fake = st.slider(
        "Fake threshold",
        min_value=0.5,
        max_value=0.95,
        value=0.75,
        step=0.05,
        help="Above this → FAKE"
    )
    threshold_suspicious = st.slider(
        "Suspicious threshold",
        min_value=0.3,
        max_value=0.7,
        value=0.45,
        step=0.05,
        help="Above this → SUSPICIOUS"
    )
    st.caption(f"FAKE if prob > {threshold_fake}")
    st.caption(f"SUSPICIOUS if prob > {threshold_suspicious}")
    st.caption(f"REAL if prob < {threshold_suspicious}")

# ── Input area ────────────────────────────────────────────
st.subheader("Paste a job description")

job_text = st.text_area(
    "Job description",
    height=250,
    placeholder="Paste the full job posting here..."
)

company_name = st.text_input(
    "Company name (optional)",
    placeholder="Leave empty if not provided"
)

analyse_button = st.button("Analyse", type="primary")

if not analyse_button or not job_text.strip():
    st.info("Paste a job description above and click Analyse")
    st.stop()

# ── Run pipeline ──────────────────────────────────────────
with st.spinner("Analysing job posting..."):

    cleaned = clean_text(job_text)

    row = pd.DataFrame([{
        "description": job_text,
        "clean_text": cleaned,
        "company": company_name,
        "label": -1
    }])

    tfidf = vectorizer.transform([cleaned])
    red_flags = extract_red_flags(row)
    red_flags_sparse = csr_matrix(red_flags.values)
    X_input = hstack([tfidf, red_flags_sparse])

    prob_fake = model.predict_proba(X_input)[0][0]

    if prob_fake > threshold_fake:
        verdict = "FAKE"
    elif prob_fake > threshold_suspicious:
        verdict = "SUSPICIOUS"
    else:
        verdict = "REAL"

# ── Verdict display ───────────────────────────────────────
st.divider()
st.subheader("Analysis Result")

col1, col2, col3 = st.columns(3)
col1.metric("Verdict", verdict)
col2.metric("Fraud probability", f"{prob_fake:.1%}")
col3.metric("Confidence", f"{max(prob_fake, 1-prob_fake):.1%}")

if verdict == "FAKE":
    st.error("This job posting shows strong signs of fraud.")
elif verdict == "SUSPICIOUS":
    st.warning("This job posting has some suspicious signals. Proceed with caution.")
else:
    st.success("This job posting appears legitimate.")

st.divider()

# ── Red flag checklist ────────────────────────────────────
st.subheader("Red flag analysis")

red_flag_report = get_red_flag_report(row)

col1, col2 = st.columns(2)

flags_found = {k: v for k, v in red_flag_report.items() if v}
flags_clear = {k: v for k, v in red_flag_report.items() if not v}

with col1:
    st.markdown("**Flags detected:**")
    if flags_found:
        for flag, value in flags_found.items():
            if isinstance(value, bool):
                st.markdown(f"🚩 {flag}")
            else:
                st.markdown(f"🚩 {flag}: {value}")
    else:
        st.markdown("✅ No red flags detected")

with col2:
    st.markdown("**Trust signals:**")
    for flag in flags_clear:
        st.markdown(f"✅ {flag.replace('has_', '').replace('_', ' ').capitalize()}: OK")

st.divider()

# ── SHAP word importance ──────────────────────────────────
st.subheader("What drove this prediction?")

RED_FLAG_NAMES = [
    "has_suspicious_email", "has_urgent_language",
    "exclamation_count", "uppercase_ratio",
    "has_salary", "no_company", "description_length",
    "has_wfh", "has_no_experience", "url_count"
]

try:
    top_fake_words, top_real_words = explain_prediction(
        model, X_input, vectorizer, RED_FLAG_NAMES
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Top signals pushing towards FAKE:**")
        for _, row_shap in top_real_words.head(5).iterrows():
            feature = row_shap["feature"].replace("_", " ")
            score = abs(row_shap["shap_value"])
            st.markdown(f"🔴 `{feature}` (+{score:.3f})")

    with col2:
        st.markdown("**Top signals pushing towards REAL:**")
        for _, row_shap in top_fake_words.head(5).iterrows():
            feature = row_shap["feature"].replace("_", " ")
            score = row_shap["shap_value"]
            st.markdown(f"🟢 `{feature}` (-{score:.3f})")

except Exception as e:
    st.info("SHAP explanation not available for this input.")

st.divider()
st.caption("Model: XGBoost — ROC-AUC 0.9983 on test set")
st.caption("Training data: 133 real jobs (LinkedIn) + 319 fake jobs (EMSCAD)")
st.caption("Not a substitute for thorough job research.")