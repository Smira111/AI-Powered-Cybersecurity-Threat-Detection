# ============================================================
#  src/model_trainer.py
#  Trains Logistic Regression, Random Forest, and
#  Isolation Forest (anomaly detection)
# ============================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, IsolationForest
from sklearn.metrics         import (accuracy_score, precision_score,
                                      recall_score, f1_score,
                                      classification_report)
import joblib
import os


def train_model(X: np.ndarray, y: pd.Series):
    """
    Train three models and save them to /models.

    Returns
    -------
    models : dict  {name: fitted_model}
    X_test : test features
    y_test : test labels
    """
    os.makedirs("models", exist_ok=True)

    # ── Train / Test split ───────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Train samples : {len(X_train):,} | Test samples : {len(X_test):,}")

    models = {}

    # ── 1. Logistic Regression ───────────────────────────────
    print("  Training Logistic Regression...")
    lr = LogisticRegression(max_iter=500, random_state=42, class_weight="balanced")
    lr.fit(X_train, y_train)
    joblib.dump(lr, "models/logistic_regression.pkl")
    models["Logistic Regression"] = lr

    # ── 2. Random Forest ────────────────────────────────────
    print("  Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=15,
        random_state=42, class_weight="balanced", n_jobs=-1
    )
    rf.fit(X_train, y_train)
    joblib.dump(rf, "models/random_forest.pkl")
    models["Random Forest"] = rf

    # ── 3. Isolation Forest (unsupervised anomaly detection) ─
    print("  Training Isolation Forest (anomaly detection)...")
    iso = IsolationForest(
        n_estimators=100, contamination=0.3,
        random_state=42, n_jobs=-1
    )
    iso.fit(X_train)
    joblib.dump(iso, "models/isolation_forest.pkl")
    models["Isolation Forest"] = iso

    print("  All models saved to /models")
    return models, X_test, y_test


def evaluate_model(model, X_test: np.ndarray, y_test: pd.Series,
                   model_name: str = "Model"):
    """
    Print accuracy, precision, recall, F1 and full report.
    Isolation Forest uses its own predict mapping.
    """
    if isinstance(model, IsolationForest):
        # IsolationForest returns -1 (anomaly) / 1 (normal)
        raw = model.predict(X_test)
        y_pred = np.where(raw == -1, 1, 0)   # map to binary
    else:
        y_pred = model.predict(X_test)

    acc  = accuracy_score (y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score   (y_test, y_pred, zero_division=0)
    f1   = f1_score       (y_test, y_pred, zero_division=0)

    print(f"  Accuracy  : {acc :.4f}  ({acc *100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec :.4f}")
    print(f"  F1-Score  : {f1  :.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=["Normal", "Attack"],
                                 zero_division=0))

    # Save results to CSV
    results_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
        "Score" : [acc, prec, rec, f1]
    })
    safe_name = model_name.replace(" ", "_")
    results_df.to_csv(f"outputs/eval_{safe_name}.csv", index=False)
    print(f"  Saved evaluation → outputs/eval_{safe_name}.csv")

    return acc, prec, rec, f1
