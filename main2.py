# ============================================================
#  AI-Powered Cybersecurity Threat Detection System
#  main.py  –  Run the full pipeline end-to-end
# ============================================================

from data_loader import load_dataset
from preprocessing    import preprocess_data
from feature_engineering import engineer_features
from model_trainer    import train_model, evaluate_model
from threat_detector  import detect_threats
from visualizer       import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_anomaly_scores,
    plot_roc_curve,
)
import os



# ── Output folder ────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)
os.makedirs("models",  exist_ok=True)
os.makedirs("images",  exist_ok=True)

def main():
    print("=" * 60)
    print("  AI-POWERED CYBERSECURITY THREAT DETECTION SYSTEM")
    print("=" * 60)

    # ── Phase 1: Load dataset ────────────────────────────────
    print("\n[Phase 1] Loading dataset...")
    df = load_dataset()
    print(f"  Dataset shape : {df.shape}")
    print(f"  Columns       : {list(df.columns)[:6]} ...")
    df.to_csv("outputs/raw_data_preview.csv", index=False)
    print("  Saved raw preview → outputs/raw_data_preview.csv")

    # ── Phase 2: Preprocess ──────────────────────────────────
    print("\n[Phase 2] Preprocessing data...")
    X, y, scaler = preprocess_data(df)
    print(f"  Feature matrix : {X.shape}")
    print(f"  Label counts   :\n{y.value_counts().to_string()}")

    # ── Phase 3: Feature engineering ────────────────────────
    print("\n[Phase 3] Feature engineering...")
    X_engineered, feature_names = engineer_features(X)
    print(f"  Engineered features : {X_engineered.shape[1]}")

    # ── Phase 4: Visualise class distribution ────────────────
    print("\n[Phase 4] Visualising class distribution...")
    plot_class_distribution(y, save_path="images/class_distribution.png")
    print("  Saved → images/class_distribution.png")

    # ── Phase 5: Train models ────────────────────────────────
    print("\n[Phase 5] Training models...")
    models, X_test, y_test = train_model(X_engineered, y)

    # ── Phase 6: Evaluate ────────────────────────────────────
    print("\n[Phase 6] Evaluating models...")
    for name, mdl in models.items():
        print(f"\n  --- {name} ---")
        evaluate_model(mdl, X_test, y_test, model_name=name)
        plot_confusion_matrix(mdl, X_test, y_test,
                              model_name=name,
                              save_path=f"images/confusion_matrix_{name.replace(' ','_')}.png")
        plot_roc_curve(mdl, X_test, y_test,
                       model_name=name,
                       save_path=f"images/roc_curve_{name.replace(' ','_')}.png")

    # ── Phase 7: Feature importance (Random Forest) ─────────
    print("\n[Phase 7] Plotting feature importance...")
    plot_feature_importance(models["Random Forest"], feature_names,
                            save_path="images/feature_importance.png")

    # ── Phase 8: Anomaly detection + alerts ─────────────────
    print("\n[Phase 8] Running threat detection & anomaly scoring...")
    alerts_df = detect_threats(models["Random Forest"], X_engineered, y, scaler)
    alerts_df.to_csv("outputs/threat_alerts.csv", index=False)
    print(f"  Total alerts generated : {len(alerts_df)}")
    print("  Saved → outputs/threat_alerts.csv")
    plot_anomaly_scores(alerts_df, save_path="images/anomaly_scores.png")

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("  Check /images for graphs and /outputs for CSV reports")
    print("=" * 60)

if __name__ == "__main__":
    main()
