# 🛡️ SentinelGuard: Banking Fraud Intelligence & Explainable Risk Scoring

**SentinelGuard** is an end-to-end AI/ML FinTech application built with Python, XGBoost, Scikit-Learn Autoencoders, SHAP, and Streamlit. It detects fraudulent banking transactions under heavy class imbalance (~2% fraud rate), quantifies behavioral anomalies, and produces real-time, regulator-friendly explanations for every risk decision.

---

## 🏗️ Project Architecture

```text
SentinelGuard/
├── .streamlit/
│   └── config.toml            # Dark-mode FinTech UI theme
├── data/
│   ├── transactions.csv       # Synthetic 6,000-row banking dataset (auto-generated)
│   └── scored_transactions.csv
├── models/
│   ├── xgboost_model.joblib   # Cost-sensitive XGBoost classifier
│   ├── autoencoder_model.joblib
│   ├── scaler.joblib          # Fitted ColumnTransformer (StandardScaler + OneHotEncoder)
│   ├── model_metadata.joblib
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_generator.py      # Synthetic banking transaction generator (6,000 tx, ~2% fraud)
│   ├── train_pipeline.py      # Dual-engine training (XGBoost + Autoencoder) & evaluation
│   └── explainability.py      # Global & local SHAP TreeExplainer integration
├── app.py                     # 4-tab interactive Streamlit FinTech dashboard
├── requirements.txt
└── README.md
```

---

## 🧠 AI/ML Methodology

1. **Realistic Synthetic Banking Data (`src/data_generator.py`)**
   - Generates **6,000 transactions** with a **~2% fraud rate (120 cases)** across three realistic fraud archetypes: high-value account takeovers/wires, rapid card-testing velocity bursts, and untrusted/distant device purchases.
   - Features: `Transaction_ID`, `Timestamp`, `Amount`, `Merchant_Category`, `Transaction_Type` (`Online`, `POS`, `ATM`, `Wire`), `Location_Distance_km`, `Device_Score`, `Account_Age_Days`, `Velocity_1h`, and `Is_Fraud`.

2. **Dual-Engine Risk Scoring (`src/train_pipeline.py`)**
   - **Cost-Sensitive XGBoost:** Uses `scale_pos_weight` ($\approx 49$) to heavily penalize false negatives on imbalanced fraud data.
   - **Unsupervised Autoencoder (`MLPRegressor`):** Trained exclusively on normal transactions (`Is_Fraud == 0`) to measure reconstruction MSE as a 0–100 **Anomaly Score**.
   - **Unified Risk Score (0–100):** Combines `75%` XGBoost Fraud Probability and `25%` Autoencoder Anomaly Score into actionable tiers:
     - **Low (`0–39`):** Auto-approve
     - **Medium (`40–69`):** Step-up MFA / review
     - **High/Critical (`70–100`):** Block & escalate to Alerts Queue

3. **Explainable AI (`src/explainability.py`)**
   - Powered by `shap.TreeExplainer` on XGBoost.
   - Delivers both **global feature importance** (mean `|SHAP|` + beeswarm plot) and **per-transaction directional attribution** showing why a transaction was flagged.

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Training Pipeline (Optional — `app.py` auto-trains if artifacts are missing)
```bash
python -m src.data_generator
python -m src.train_pipeline
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.
