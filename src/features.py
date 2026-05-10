import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
import joblib
import os

URGENT_WORDS = [
    "urgent", "immediately", "asap", "right away",
    "no experience", "work from home", "earn", "weekly pay",
    "guaranteed", "wire transfer", "western union",
    "click here", "apply now", "limited time"
]

SUSPICIOUS_DOMAINS = ["gmail", "yahoo", "hotmail", "outlook", "aol"]

def extract_red_flags(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame()
    text = df["description"].fillna("").str.lower()
    original = df["description"].fillna("")

    # 1. Suspicious email domain
    features["has_suspicious_email"] = text.apply(
        lambda t: int(any(d in t for d in SUSPICIOUS_DOMAINS))
    )

    # 2. Urgent language
    features["has_urgent_language"] = text.apply(
        lambda t: int(any(w in t for w in URGENT_WORDS))
    )

    # 3. Exclamation marks count
    features["exclamation_count"] = original.apply(
        lambda t: t.count("!")
    )

    # 4. Uppercase ratio
    features["uppercase_ratio"] = original.apply(
        lambda t: sum(1 for c in t if c.isupper()) / (len(t) + 1)
    )

    # 5. Has salary mentioned
    features["has_salary"] = text.apply(
        lambda t: int(bool(re.search(r"\$[\d,]+|\d+k|\d+,000", t)))
    )

    # 6. No company name
    features["no_company"] = df["company"].apply(
        lambda t: int(pd.isna(t) or str(t).strip() == "")
    )

    # 7. Description length
    features["description_length"] = df["clean_text"].apply(
        lambda t: len(str(t).split())
    )

    # 8. Work from home mentions
    features["has_wfh"] = text.apply(
        lambda t: int("work from home" in t or "remote" in t)
    )

    # 9. No experience required
    features["has_no_experience"] = text.apply(
        lambda t: int("no experience" in t or "no qualification" in t)
    )

    # 10. URL count
    features["url_count"] = original.apply(
        lambda t: len(re.findall(r"http\S+|www\S+", t))
    )

    return features

def build_features(df: pd.DataFrame, 
                   train: bool = True,
                   vectorizer=None):
    
    os.makedirs("outputs", exist_ok=True)

    # ── TF-IDF ────────────────────────────────────────────
    if train:
        vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        tfidf_matrix = vectorizer.fit_transform(df["clean_text"])
        joblib.dump(vectorizer, "outputs/tfidf_vectorizer.pkl")
        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    else:
        tfidf_matrix = vectorizer.transform(df["clean_text"])

    # ── Red flag features ─────────────────────────────────
    red_flags = extract_red_flags(df)
    red_flags_sparse = csr_matrix(red_flags.values)

    # ── Combine both ──────────────────────────────────────
    X = hstack([tfidf_matrix, red_flags_sparse])
    y = df["label"].values

    print(f"Final feature matrix: {X.shape}")
    print(f"Labels: {y.sum()} real, {(y==0).sum()} fake")

    return X, y, vectorizer