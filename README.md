# 🛡️ AI-Powered Cybersecurity Threat Detection System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.2%2B-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> An end-to-end machine learning system that detects cyber threats such as DoS attacks, port scans, brute-force attempts, and privilege escalation — built using Python, Scikit-learn, and Streamlit.

---

## 📌 Problem Statement

Traditional rule-based security systems fail to detect **new and evolving cyber threats**. This project uses machine learning to analyze network traffic patterns and automatically flag anomalies — the same approach used by IBM Security, Palo Alto Networks, and Google Chronicle.

---

## 🏭 Industry Relevance

| Company | Use Case |
|---------|----------|
| Google  | Real-time anomaly detection in GCP traffic |
| Microsoft | Azure Sentinel SIEM threat intelligence |
| IBM     | QRadar intrusion detection |
| Palo Alto | ML-based firewall threat detection |
| Banks   | Fraud detection via network behavior analysis |

---

## 🧰 Tech Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.9+ |
| ML Models | Random Forest, Logistic Regression, Isolation Forest |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Model Saving | Joblib |

---

## 🏗️ Architecture

```
Raw Network Traffic Data
        │
        ▼
┌─────────────────────┐
│   data_loader.py    │  ← Load NSL-KDD / CICIDS / Synthetic dataset
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  preprocessing.py   │  ← Clean, encode, scale features
└────────┬────────────┘
         │
         ▼
┌──────────────────────────┐
│ feature_engineering.py   │  ← Byte ratio, error rate, traffic burst flag
└────────┬─────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│           model_trainer.py              │
│  ┌───────────┐ ┌──────────┐ ┌────────┐ │
│  │ Logistic  │ │  Random  │ │Isolation│ │
│  │Regression │ │  Forest  │ │ Forest  │ │
│  └───────────┘ └──────────┘ └────────┘ │
└────────┬────────────────────────────────┘
         │
         ▼
┌─────────────────────┐
│  threat_detector.py │  ← Predict + generate severity alerts
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│    visualizer.py    │  ← Confusion matrix, ROC, feature importance
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Streamlit Dashboard│  ← Interactive UI (app.py)
└─────────────────────┘
```

---

## 📁 Folder Structure

```
AI-Cybersecurity-Threat-Detection/
│
├── data/                        # Dataset files (NSL-KDD, CICIDS, or synthetic)
│   └── synthetic_network_traffic.csv
│
├── src/                         # Core source code modules
│   ├── __init__.py
│   ├── data_loader.py           # Load real or synthetic dataset
│   ├── preprocessing.py         # Clean, encode, scale
│   ├── feature_engineering.py   # Create new features
│   ├── model_trainer.py         # Train + evaluate models
│   ├── threat_detector.py       # Generate threat alerts
│   └── visualizer.py            # All graphs and plots
│
├── models/                      # Saved trained models (.pkl)
├── outputs/                     # CSV reports (alerts, eval results)
├── images/                      # Generated graphs
├── notebooks/                   # Jupyter exploration notebooks
├── docs/                        # Documentation
│
├── app.py                       # Streamlit dashboard
├── main.py                      # CLI pipeline runner
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Step 1 — Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/AI-Cybersecurity-Threat-Detection.git
cd AI-Cybersecurity-Threat-Detection
```

### Step 2 — Create virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Option A — Streamlit Dashboard (recommended)
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### Option B — CLI Pipeline
```bash
python main.py
```
Outputs saved to `/images` and `/outputs`.

### Option C — Use Real Dataset (NSL-KDD)
1. Download from: https://www.unb.ca/cic/datasets/nsl.html
2. Place `KDDTrain+.txt` in the `/data` folder
3. Run either command above — the loader detects it automatically

---

## 📊 Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | ~87% | ~85% | ~89% | ~87% |
| Random Forest | ~95% | ~94% | ~96% | ~95% |
| Isolation Forest | ~82% | ~80% | ~84% | ~82% |

> Results vary slightly with each synthetic dataset generation. Real NSL-KDD scores are typically higher.

---

## 🔍 Attack Types Detected

| Attack Type | Description |
|-------------|-------------|
| DoS / DDoS | Denial of Service — floods target with traffic |
| Probe / Port Scan | Scanning network for open ports/vulnerabilities |
| R2L (Remote to Local) | Unauthorized access from remote machine |
| U2R (User to Root) | Privilege escalation attacks |

---

## 📸 Screenshots

> Add screenshots here after running the project:
- `images/class_distribution.png`
- `images/confusion_matrix_Random_Forest.png`
- `images/feature_importance.png`
- `images/anomaly_scores.png`
- `images/roc_curve_Random_Forest.png`

---

## 🎓 Learning Outcomes

- Understanding of supervised and unsupervised ML for security
- Feature engineering on network traffic data
- Model evaluation with imbalanced datasets (Precision, Recall, F1)
- Anomaly detection using Isolation Forest
- Building production-style ML pipelines
- Creating interactive security dashboards with Streamlit

---

## 💼 Interview Preparation

Key questions this project prepares you for:
1. What is anomaly detection and how is it used in cybersecurity?
2. Why is Recall more important than Accuracy in threat detection?
3. What is the difference between supervised and unsupervised detection?
4. How does Random Forest handle imbalanced datasets?
5. What is a confusion matrix and what do FP/FN mean in security context?

---

## 📄 License

MIT License — free to use for learning and portfolio purposes.

---

## 🙋 Author

Built as a portfolio/internship project demonstrating AI applications in cybersecurity.
```
⭐ Star this repo if you found it helpful!
```
