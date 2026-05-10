import shap
import numpy as np
import pandas as pd
import joblib
import os

def explain_prediction(model, X_single, vectorizer, red_flag_names: list):
    """
    Explains one prediction using SHAP.
    X_single = one row of the feature matrix (1 × 5010)
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_single)

    # Get TF-IDF feature names
    tfidf_names = vectorizer.get_feature_names_out().tolist()
    all_feature_names = tfidf_names + red_flag_names

    # Get SHAP values for this prediction
    if isinstance(shap_values, list):
        sv = shap_values[0][0]
    else:
        sv = shap_values[0]

    # Pair feature names with SHAP values
    shap_df = pd.DataFrame({
        "feature": all_feature_names,
        "shap_value": sv
    })

    # Top words pushing towards FAKE (positive SHAP = towards fake)
    top_fake = shap_df[shap_df["shap_value"] > 0]\
        .sort_values("shap_value", ascending=False)\
        .head(10)

    # Top words pushing towards REAL (negative SHAP = towards real)
    top_real = shap_df[shap_df["shap_value"] < 0]\
        .sort_values("shap_value", ascending=True)\
        .head(5)

    return top_fake, top_real


def get_red_flag_report(df_single: pd.DataFrame) -> dict:
    """
    Returns a human-readable red flag report for one job posting.
    """
    from src.features import extract_red_flags

    flags = extract_red_flags(df_single).iloc[0]

    report = {
        "Suspicious email domain": bool(flags["has_suspicious_email"]),
        "Urgent language detected": bool(flags["has_urgent_language"]),
        "Exclamation marks":        int(flags["exclamation_count"]),
        "High uppercase ratio":     bool(flags["uppercase_ratio"] > 0.15),
        "Salary mentioned":         bool(flags["has_salary"]),
        "No company name":          bool(flags["no_company"]),
        "Very short description":   bool(flags["description_length"] < 30),
        "Work from home language":  bool(flags["has_wfh"]),
        "No experience required":   bool(flags["has_no_experience"]),
        "Multiple URLs detected":   bool(flags["url_count"] > 1),
    }

    return report