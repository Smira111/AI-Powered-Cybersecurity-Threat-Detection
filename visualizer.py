# ============================================================
#  src/visualizer.py
#  All graphs: class distribution, confusion matrix,
#  feature importance, anomaly scores, ROC curve
# ============================================================

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
from sklearn.ensemble import IsolationForest
import os

# ── Global style ─────────────────────────────────────────────
DARK_BG   = "#0d1117"
ACCENT    = "#00e5ff"
ORANGE    = "#ff9800"
GREEN     = "#39d353"
RED       = "#f85149"
TEXT_CLR  = "#c9d1d9"
GRID_CLR  = "#21262d"

plt.rcParams.update({
    "figure.facecolor" : DARK_BG,
    "axes.facecolor"   : "#161b22",
    "axes.edgecolor"   : GRID_CLR,
    "axes.labelcolor"  : TEXT_CLR,
    "xtick.color"      : TEXT_CLR,
    "ytick.color"      : TEXT_CLR,
    "text.color"       : TEXT_CLR,
    "grid.color"       : GRID_CLR,
    "grid.linewidth"   : 0.5,
    "font.family"      : "monospace",
})

os.makedirs("images", exist_ok=True)


# ── 1. Class distribution ────────────────────────────────────
def plot_class_distribution(y: pd.Series, save_path: str):
    counts = y.value_counts().sort_index()
    labels = ["Normal", "Attack"]
    colors = [GREEN, RED]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, counts.values, color=colors, width=0.4, edgecolor=DARK_BG)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                f"{val:,}", ha="center", va="bottom", fontsize=11, color=TEXT_CLR)
    ax.set_title("Class Distribution: Normal vs Attack", fontsize=13, color=ACCENT, pad=12)
    ax.set_ylabel("Count", color=TEXT_CLR)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {save_path}")


# ── 2. Confusion matrix ──────────────────────────────────────
def plot_confusion_matrix(model, X_test, y_test,
                          model_name: str, save_path: str):
    if isinstance(model, IsolationForest):
        raw   = model.predict(X_test)
        y_pred = np.where(raw == -1, 1, 0)
    else:
        y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Attack"],
                yticklabels=["Normal", "Attack"],
                linewidths=0.5, linecolor=DARK_BG,
                annot_kws={"size": 14}, ax=ax)
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=12, color=ACCENT, pad=10)
    ax.set_xlabel("Predicted", color=TEXT_CLR)
    ax.set_ylabel("Actual",    color=TEXT_CLR)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {save_path}")


# ── 3. Feature importance (Random Forest) ───────────────────
def plot_feature_importance(model, feature_names: list, save_path: str,
                             top_n: int = 15):
    importances = model.feature_importances_
    indices     = np.argsort(importances)[-top_n:]
    names       = [feature_names[i] for i in indices]
    vals        = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors  = [ACCENT if v >= np.percentile(vals, 70) else ORANGE for v in vals]
    ax.barh(names, vals, color=colors, edgecolor=DARK_BG)
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)",
                 fontsize=12, color=ACCENT, pad=10)
    ax.set_xlabel("Importance Score", color=TEXT_CLR)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {save_path}")


# ── 4. Anomaly / threat score distribution ──────────────────
def plot_anomaly_scores(alerts_df: pd.DataFrame, save_path: str):
    if alerts_df.empty:
        print("  No alerts to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Threat Detection Analysis", fontsize=14, color=ACCENT)

    # Subplot 1: Severity pie
    sev_counts = alerts_df["Severity"].value_counts()
    sev_colors = {"CRITICAL": RED, "HIGH": ORANGE, "MEDIUM": "#f0e040", "LOW": GREEN}
    pie_colors = [sev_colors.get(s, ACCENT) for s in sev_counts.index]
    axes[0].pie(sev_counts.values, labels=sev_counts.index,
                colors=pie_colors, autopct="%1.1f%%",
                startangle=90, textprops={"color": TEXT_CLR})
    axes[0].set_title("Alerts by Severity", color=ACCENT)
    axes[0].set_facecolor("#161b22")

    # Subplot 2: Confidence score histogram
    axes[1].hist(alerts_df["Confidence_Score"], bins=20,
                 color=ORANGE, edgecolor=DARK_BG, alpha=0.85)
    axes[1].axvline(0.75, color=RED,   linestyle="--", label="High threshold")
    axes[1].axvline(0.55, color=ACCENT, linestyle="--", label="Medium threshold")
    axes[1].set_title("Confidence Score Distribution", color=ACCENT)
    axes[1].set_xlabel("Confidence Score", color=TEXT_CLR)
    axes[1].set_ylabel("Count",            color=TEXT_CLR)
    axes[1].legend(facecolor="#161b22", labelcolor=TEXT_CLR)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {save_path}")


# ── 5. ROC Curve ────────────────────────────────────────────
def plot_roc_curve(model, X_test, y_test,
                   model_name: str, save_path: str):
    if isinstance(model, IsolationForest):
        scores = -model.score_samples(X_test)
    elif hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        print(f"  {model_name} does not support probability output. Skipping ROC.")
        return

    fpr, tpr, _ = roc_curve(y_test, scores)
    roc_auc      = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color=ACCENT, lw=2,
            label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color=GRID_CLR, linestyle="--", label="Random guess")
    ax.fill_between(fpr, tpr, alpha=0.1, color=ACCENT)
    ax.set_title(f"ROC Curve – {model_name}", fontsize=12, color=ACCENT, pad=10)
    ax.set_xlabel("False Positive Rate", color=TEXT_CLR)
    ax.set_ylabel("True Positive Rate",  color=TEXT_CLR)
    ax.legend(facecolor="#161b22", labelcolor=TEXT_CLR)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {save_path}")
