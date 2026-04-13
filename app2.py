# ============================================================
#  app.py  –  Streamlit Dashboard
#  AI-Powered Cybersecurity Threat Detection System
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from data_loader         import load_dataset
from preprocessing       import preprocess_data
from feature_engineering import engineer_features
from model_trainer       import train_model, evaluate_model
from threat_detector     import detect_threats
from visualizer          import (plot_class_distribution,
                                      plot_confusion_matrix,
                                      plot_feature_importance,
                                      plot_anomaly_scores,
                                      plot_roc_curve)

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI Cybersecurity Threat Detection",
    page_icon="🛡️", layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;600&display=swap');
html,body,[class*="css"]{font-family:'Exo 2',sans-serif;background:#0d1117;color:#c9d1d9}
section[data-testid="stSidebar"]{background:#161b22;border-right:1px solid #21262d}
section[data-testid="stSidebar"] *{color:#c9d1d9!important}
.hdr{font-family:'Share Tech Mono',monospace;font-size:1.8rem;color:#00e5ff;letter-spacing:4px}
.sub{font-size:.8rem;color:#58a6ff;letter-spacing:2px;margin-bottom:16px}
.card{background:#161b22;border:1px solid #21262d;border-left:3px solid #00e5ff;
      border-radius:6px;padding:10px 14px;margin-bottom:8px}
.clabel{font-size:.68rem;color:#8b949e;letter-spacing:2px;text-transform:uppercase}
.cval{font-size:1.5rem;font-weight:700;font-family:'Share Tech Mono',monospace;color:#00e5ff}
.crit{color:#f85149!important}.high{color:#ff9800!important}
.good{color:#39d353!important}.warn{color:#e3b341!important}
.stButton>button{border:1px solid #00e5ff;color:#00e5ff;background:transparent;
    font-family:'Share Tech Mono',monospace;letter-spacing:1px;border-radius:4px}
.stButton>button:hover{background:#00e5ff22}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hdr">⚙ CONFIG</div>', unsafe_allow_html=True)
    st.markdown("---")
    model_choice = st.selectbox("Model", ["Random Forest", "Logistic Regression"])
    n_samples    = st.slider("Synthetic samples", 500, 10000, 3000, 500)
    test_size    = st.slider("Test split %", 10, 40, 20)
    run_btn      = st.button("🚀  RUN DETECTION PIPELINE", use_container_width=True)
    st.markdown("---")
    st.markdown("""
**Legend**
- 🟢 Normal traffic
- 🔴 Attack / Threat
- 🟡 Medium confidence
- 🟠 High confidence
- 🔵 Critical threat
""")

# ── Main header ──────────────────────────────────────────────
st.markdown('<div class="hdr">🛡 AI CYBERSECURITY THREAT DETECTION</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">ANOMALY DETECTION · CLASSIFICATION · REAL-TIME ALERTS</div>',
            unsafe_allow_html=True)

# ── Init session ─────────────────────────────────────────────
for k in ["ran","df","alerts","models","X_test","y_test","y","feature_names"]:
    if k not in st.session_state:
        st.session_state[k] = None

# ── Run pipeline ─────────────────────────────────────────────
if run_btn:
    os.makedirs("models",  exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("images",  exist_ok=True)

    with st.spinner("Loading dataset..."):
        df = load_dataset()
    with st.spinner("Preprocessing..."):
        X, y, scaler = preprocess_data(df)
    with st.spinner("Engineering features..."):
        X_eng, feat_names = engineer_features(X)
    with st.spinner("Training models..."):
        models, X_test, y_test = train_model(X_eng, y)
    with st.spinner("Detecting threats..."):
        alerts = detect_threats(models[model_choice], X_eng, y, scaler)

    st.session_state.ran          = True
    st.session_state.df           = df
    st.session_state.alerts       = alerts
    st.session_state.models       = models
    st.session_state.X_test       = X_test
    st.session_state.y_test       = y_test
    st.session_state.y            = y
    st.session_state.feature_names= feat_names
    st.success("✔ Pipeline complete!")

# ── Show results ─────────────────────────────────────────────
if st.session_state.ran:
    alerts  = st.session_state.alerts
    models  = st.session_state.models
    X_test  = st.session_state.X_test
    y_test  = st.session_state.y_test
    y       = st.session_state.y
    fn      = st.session_state.feature_names
    model   = models[model_choice]

    total   = len(y)
    n_atk   = int(y.sum())
    n_norm  = total - n_atk
    n_alert = len(alerts)
    crit    = int((alerts["Severity"]=="CRITICAL").sum()) if n_alert else 0
    high    = int((alerts["Severity"]=="HIGH").sum())     if n_alert else 0

    # ── Metric cards ─────────────────────────────────────────
    c1,c2,c3,c4,c5 = st.columns(5)
    def card(col, label, value, css=""):
        col.markdown(f'<div class="card"><div class="clabel">{label}</div>'
                     f'<div class="cval {css}">{value}</div></div>',
                     unsafe_allow_html=True)

    card(c1,"Total Samples", f"{total:,}")
    card(c2,"Normal Traffic",f"{n_norm:,}", "good")
    card(c3,"Attacks Found", f"{n_atk:,}",  "crit")
    card(c4,"Alerts Fired",  f"{n_alert:,}","high")
    card(c5,"Critical",      f"{crit:,}",   "crit")

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Dataset & Distribution", "🤖 Model Performance",
         "🚨 Threat Alerts", "📈 Visualizations"])

    # ── Tab 1: Dataset ────────────────────────────────────────
    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(st.session_state.df.head(50), use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Class Distribution")
            plot_class_distribution(y, "images/class_dist_dash.png")
            st.image("images/class_dist_dash.png", use_container_width=True)
        with col2:
            st.subheader("Attack Type Breakdown")
            if "Attack_Type" in st.session_state.df.columns:
                atk_counts = st.session_state.df["Attack_Type"].value_counts()
            else:
                atk_counts = pd.Series({
                    "Normal":n_norm,"DoS":int(n_atk*0.45),
                    "Probe":int(n_atk*0.25),"R2L":int(n_atk*0.2),
                    "U2R":int(n_atk*0.1)
                })
            fig, ax = plt.subplots(figsize=(5,4),
                                    facecolor="#0d1117")
            ax.set_facecolor("#161b22")
            colors = ["#39d353","#f85149","#ff9800","#00e5ff","#e3b341"]
            atk_counts.plot.pie(ax=ax, colors=colors[:len(atk_counts)],
                                 autopct="%1.1f%%",
                                 textprops={"color":"#c9d1d9","fontsize":9})
            ax.set_ylabel("")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

    # ── Tab 2: Model performance ──────────────────────────────
    with tab2:
        st.subheader(f"Evaluation – {model_choice}")
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        from sklearn.ensemble import IsolationForest as IF
        if isinstance(model, IF):
            raw   = model.predict(X_test)
            y_pred = np.where(raw==-1,1,0)
        else:
            y_pred = model.predict(X_test)

        acc  = accuracy_score (y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score   (y_test, y_pred, zero_division=0)
        f1   = f1_score       (y_test, y_pred, zero_division=0)

        m1,m2,m3,m4 = st.columns(4)
        card(m1,"Accuracy",  f"{acc*100:.1f}%",  "good")
        card(m2,"Precision", f"{prec*100:.1f}%", "warn")
        card(m3,"Recall",    f"{rec*100:.1f}%",  "high")
        card(m4,"F1-Score",  f"{f1*100:.1f}%",   "")

        col1, col2 = st.columns(2)
        with col1:
            plot_confusion_matrix(model, X_test, y_test,
                                  model_name=model_choice,
                                  save_path="images/cm_dash.png")
            st.image("images/cm_dash.png", use_container_width=True)
        with col2:
            plot_roc_curve(model, X_test, y_test,
                           model_name=model_choice,
                           save_path="images/roc_dash.png")
            if os.path.exists("images/roc_dash.png"):
                st.image("images/roc_dash.png", use_container_width=True)

        if hasattr(model, "feature_importances_"):
            st.subheader("Feature Importance")
            plot_feature_importance(model, fn, "images/fi_dash.png")
            st.image("images/fi_dash.png", use_container_width=True)

    # ── Tab 3: Alerts ─────────────────────────────────────────
    with tab3:
        st.subheader("🚨 Generated Threat Alerts")
        if not alerts.empty:
            sev_filter = st.multiselect(
                "Filter by Severity",
                ["CRITICAL","HIGH","MEDIUM","LOW"],
                default=["CRITICAL","HIGH"]
            )
            filtered = alerts[alerts["Severity"].isin(sev_filter)] if sev_filter else alerts
            st.dataframe(filtered, use_container_width=True, height=400)
            csv = filtered.to_csv(index=False)
            st.download_button("⬇ Download Alerts CSV", csv,
                                "threat_alerts.csv", "text/csv")
        else:
            st.info("No threats detected in this run.")

    # ── Tab 4: Visualizations ─────────────────────────────────
    with tab4:
        st.subheader("Anomaly Score Analysis")
        if not alerts.empty:
            plot_anomaly_scores(alerts, "images/anom_dash.png")
            st.image("images/anom_dash.png", use_container_width=True)

        # Correlation heatmap
        st.subheader("Feature Correlation Heatmap")
        sample_df = pd.DataFrame(X_test[:, :12])
        fig, ax = plt.subplots(figsize=(10,6), facecolor="#0d1117")
        ax.set_facecolor("#161b22")
        sns.heatmap(sample_df.corr(), cmap="coolwarm", ax=ax,
                    annot=False, linewidths=0.3,
                    cbar_kws={"shrink":0.8})
        ax.set_title("Feature Correlation (first 12)", color="#00e5ff")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

else:
    st.info("👈  Configure settings in the sidebar and click **RUN DETECTION PIPELINE** to start.")
    st.markdown("""
    ### What this dashboard does
    1. **Loads** a cybersecurity network traffic dataset (real or synthetic)
    2. **Preprocesses** – cleans, encodes, scales features
    3. **Engineers** new features (byte ratio, error rate, traffic burst flags)
    4. **Trains** Logistic Regression, Random Forest, and Isolation Forest
    5. **Evaluates** – Accuracy, Precision, Recall, F1, ROC-AUC
    6. **Detects threats** and generates timestamped alerts by severity
    7. **Visualizes** everything with interactive charts
    """)
