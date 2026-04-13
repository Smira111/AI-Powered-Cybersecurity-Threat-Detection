# ============================================================
#  src/preprocessing.py
#  Cleans raw data, encodes categoricals, scales numerics
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os


def preprocess_data(df: pd.DataFrame):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X       : np.ndarray  – feature matrix
    y       : pd.Series   – binary label (0=Normal, 1=Attack)
    scaler  : fitted StandardScaler
    """
    df = df.copy()

    # ── Step 1: Drop duplicates & irrelevant columns ─────────
    df.drop_duplicates(inplace=True)

    drop_cols = [c for c in ["Timestamp", "Flow ID", "Source IP",
                              "Destination IP", "Attack_Type"] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)
    print(f"  Dropped columns : {drop_cols}")

    # ── Step 2: Separate label ───────────────────────────────
    label_col = "Attack_Label"
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found. "
                         "Expected binary column: 0=Normal, 1=Attack")

    y = df[label_col].astype(int)
    X = df.drop(columns=[label_col])

    # ── Step 3: Handle missing values ───────────────────────
    missing_before = X.isnull().sum().sum()
    X.fillna(X.median(numeric_only=True), inplace=True)  # numeric
    for col in X.select_dtypes(include="object").columns:
        X[col].fillna(X[col].mode()[0], inplace=True)    # categorical
    print(f"  Missing values fixed : {missing_before}")

    # ── Step 4: Encode categorical columns ──────────────────
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
    if cat_cols:
        print(f"  Encoded categoricals : {cat_cols}")
        joblib.dump(encoders, "models/label_encoders.pkl")

    # ── Step 5: Remove infinite / extreme values ─────────────
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(numeric_only=True), inplace=True)

    # ── Step 6: Scale features ───────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, "models/scaler.pkl")
    print(f"  Scaling done. Feature shape : {X_scaled.shape}")

    return X_scaled, y, scaler
