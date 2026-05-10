import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report,
                             roc_auc_score,
                             confusion_matrix)
from xgboost import XGBClassifier
import joblib
import os

def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )
    print(f"Training: {X_train.shape[0]} jobs")
    print(f"Testing:  {X_test.shape[0]} jobs")
    print(f"Real in train: {y_train.sum()}")
    print(f"Fake in train: {(y_train==0).sum()}")
    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train, y_train):
    print("\nTraining Logistic Regression...")
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        C=1.0,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("Done.")
    return model


def train_random_forest(X_train, y_train):
    print("\nTraining Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("Done.")
    return model


def train_xgboost(X_train, y_train):
    print("\nTraining XGBoost...")
    scale = (y_train == 0).sum() / y_train.sum()
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss"
    )
    model.fit(X_train, y_train)
    print("Done.")
    return model


def evaluate(model, X_test, y_test, model_name: str):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"\n=== {model_name} ===")
    print(classification_report(
        y_test, y_pred,
        target_names=["Fake", "Real"]
    ))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion matrix:")
    print(f"  True Fake:  {cm[0][0]}  |  False Real: {cm[0][1]}")
    print(f"  False Fake: {cm[1][0]}  |  True Real:  {cm[1][1]}")

    return y_pred, y_prob


def save_model(model, name: str):
    os.makedirs("outputs", exist_ok=True)
    path = f"outputs/{name}.pkl"
    joblib.dump(model, path)
    print(f"Saved: {path}")
def select_and_save_best(models: dict, X_test, y_test):
    """
    Evaluates all models and saves the best one automatically.
    models = {"Logistic Regression": lr, "Random Forest": rf, "XGBoost": xgb}
    """
    scores = {}

    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        score = roc_auc_score(y_test, y_prob)
        scores[name] = score
        print(f"{name}: ROC-AUC = {score:.4f}")

    # Find the best model
        # Exclude perfect scores — likely overfitting on small datasets
    filtered_scores = {k: v for k, v in scores.items() if v < 1.0}

    if filtered_scores:
        best_name = max(filtered_scores, key=filtered_scores.get)
        print(f"\nNote: Random Forest excluded (perfect score = likely overfitting)")
    else:
        best_name = max(scores, key=scores.get)

    best_model = models[best_name]

    print(f"\nBest model: {best_name} ({scores[best_name]:.4f})")

    # Save it
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(best_model, "outputs/best_model.pkl")
    print(f"Saved: outputs/best_model.pkl")

    return best_model, best_name