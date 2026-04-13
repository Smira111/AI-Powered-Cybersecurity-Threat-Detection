# ============================================================
#  src/threat_detector.py
#  Uses trained model to detect threats and generate alerts
# ============================================================

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import datetime


# ── Threat severity thresholds ───────────────────────────────
SEVERITY_THRESHOLDS = {
    "CRITICAL" : 0.90,
    "HIGH"     : 0.75,
    "MEDIUM"   : 0.55,
    "LOW"      : 0.30,
}

ATTACK_TYPE_MAP = {
    0: "Normal",
    1: "DoS / DDoS",
    2: "Port Scan / Probe",
    3: "Brute Force / R2L",
    4: "Privilege Escalation / U2R",
}


def _get_severity(prob: float) -> str:
    for level, threshold in SEVERITY_THRESHOLDS.items():
        if prob >= threshold:
            return level
    return "LOW"


def _simulate_attack_type(row_idx: int, rng) -> str:
    """Simulates what kind of attack might have occurred."""
    attack_id = rng.choice([1, 2, 3, 4], p=[0.45, 0.25, 0.20, 0.10])
    return ATTACK_TYPE_MAP[attack_id]


def detect_threats(model, X: np.ndarray, y: pd.Series,
                   scaler=None) -> pd.DataFrame:
    """
    Runs prediction and builds an alert dataframe.

    Returns
    -------
    alerts_df : DataFrame with columns:
                [index, prediction, probability, severity,
                 attack_type, timestamp, is_true_positive]
    """
    rng = np.random.RandomState(99)
    now = datetime.datetime.now()

    if isinstance(model, IsolationForest):
        raw   = model.predict(X)
        preds = np.where(raw == -1, 1, 0)
        # IsolationForest gives anomaly score (negative = more anomalous)
        scores = -model.score_samples(X)
        # Normalise to [0,1]
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    else:
        preds  = model.predict(X)
        try:
            proba  = model.predict_proba(X)
            scores = proba[:, 1]           # probability of being attack
        except AttributeError:
            scores = preds.astype(float)

    # ── Build alert list ─────────────────────────────────────
    alerts = []
    for i, (pred, score) in enumerate(zip(preds, scores)):
        if pred == 1:                       # only log detected threats
            timestamp = now + datetime.timedelta(seconds=i * 0.5)
            severity  = _get_severity(float(score))
            atk_type  = _simulate_attack_type(i, rng)
            true_label = int(y.iloc[i]) if i < len(y) else -1

            alerts.append({
                "Alert_ID"          : f"ALERT-{i:05d}",
                "Timestamp"         : timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "Prediction"        : "ATTACK",
                "Confidence_Score"  : round(float(score), 4),
                "Severity"          : severity,
                "Simulated_Attack_Type": atk_type,
                "True_Label"        : "Attack" if true_label == 1 else "Normal",
                "True_Positive"     : true_label == 1,
                "Sample_Index"      : i,
            })

    alerts_df = pd.DataFrame(alerts)

    # ── Print summary ────────────────────────────────────────
    if len(alerts_df):
        print(f"\n  {'='*40}")
        print(f"  THREAT DETECTION SUMMARY")
        print(f"  {'='*40}")
        print(f"  Total samples  : {len(X):,}")
        print(f"  Threats flagged: {len(alerts_df):,}")
        print(f"  Detection rate : {len(alerts_df)/len(X)*100:.1f}%")
        print(f"\n  Severity Breakdown:")
        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            cnt = (alerts_df["Severity"] == sev).sum()
            bar = "█" * min(cnt // 5, 30)
            print(f"    {sev:<10}: {cnt:>4}  {bar}")
        print(f"\n  Attack Type Breakdown:")
        print(alerts_df["Simulated_Attack_Type"].value_counts().to_string())
        print(f"  {'='*40}\n")
    else:
        print("  No threats detected.")

    return alerts_df
