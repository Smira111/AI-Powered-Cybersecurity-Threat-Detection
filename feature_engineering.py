# ============================================================
#  src/feature_engineering.py
#  Creates new features from raw ones to help models detect
#  subtle attack patterns
# ============================================================

import numpy as np
import pandas as pd


def engineer_features(X: np.ndarray):
    """
    Adds engineered features on top of the scaled matrix.

    New features added
    ------------------
    - byte_ratio          : src_bytes / (dst_bytes + 1)
    - connection_intensity: duration * count
    - error_rate_combined : serror_rate + rerror_rate
    - high_traffic_flag   : 1 if request_frequency > mean + 2*std

    Returns
    -------
    X_eng         : np.ndarray with extra columns appended
    feature_names : list of column names
    """
    df = pd.DataFrame(X)
    n_original = df.shape[1]

    # ── Name original columns generically ───────────────────
    original_names = [f"feature_{i}" for i in range(n_original)]
    df.columns = original_names

    # ── Engineered features ──────────────────────────────────
    # Feature indices match the order in data_loader columns
    # (works for both synthetic and real NSL-KDD data)

    # Byte ratio: high values → possible data exfiltration
    if n_original > 2:
        df["byte_ratio"] = df["feature_0"] / (df["feature_2"] + 1e-5)

    # Connection intensity: long duration + high count → DoS
    if n_original > 17:
        df["connection_intensity"] = df["feature_0"] * df["feature_17"]

    # Combined error rate → scanning / probe activity
    if n_original > 19:
        df["error_rate_combined"] = df["feature_19"].clip(0, 1) + df["feature_20"].clip(0, 1)

    # High traffic flag: sudden burst → DDoS indicator
    if n_original > 17:
        mean_count = df["feature_17"].mean()
        std_count  = df["feature_17"].std()
        df["high_traffic_flag"] = (df["feature_17"] > mean_count + 2 * std_count).astype(int)

    feature_names = list(df.columns)
    X_eng = df.values

    print(f"  Original features    : {n_original}")
    print(f"  Engineered features  : {X_eng.shape[1] - n_original}")
    print(f"  Total features       : {X_eng.shape[1]}")

    return X_eng, feature_names
