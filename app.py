"""
SentinelGuard: Banking Fraud Intelligence & Explainable Risk Scoring
====================================================================
Interactive FinTech Streamlit dashboard combining:
- Cost-Sensitive XGBoost classification (scale_pos_weight)
- Unsupervised Autoencoder anomaly detection (reconstruction error)
- Real-time & global Explainable AI via SHAP (TreeExplainer)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import shap
import streamlit as st

from src.data_generator import (
    DEFAULT_DATA_PATH,
    MERCHANT_CATEGORIES,
    TRANSACTION_TYPES,
    generate_transactions,
)
from src.explainability import (
    compute_global_shap_summary,
    create_tree_explainer,
    explain_single_transaction,
)
from src.train_pipeline import (
    AE_MODEL_PATH,
    METADATA_PATH,
    SCALER_PATH,
    SCORED_DATA_PATH,
    XGB_MODEL_PATH,
    assign_risk_tier,
    compute_anomaly_scores,
    compute_unified_risk_score,
    run_training_pipeline,
)

# -----------------------------------------------------------------------------
# Page Configuration & Dark FinTech Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="SentinelGuard | Banking Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global FinTech Dark Theme Enhancements */
    .stApp {
        background: radial-gradient(circle at top right, #111c36 0%, #0a0f1e 55%, #070b14 100%);
        color: #F8FAFC;
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.92), rgba(15, 32, 66, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #94A3B8;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: rgba(17, 24, 39, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #38BDF8;
        margin-top: 0.3rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.03em;
    }
    .risk-low {
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.4);
    }
    .risk-medium {
        background: rgba(245, 158, 11, 0.16);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.45);
    }
    .risk-high {
        background: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 1px solid rgba(248, 113, 113, 0.5);
    }
    .section-card {
        background: rgba(17, 24, 39, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
        font-size: 0.95rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"


# -----------------------------------------------------------------------------
# Bootstrap & Cached Loaders
# -----------------------------------------------------------------------------
def ensure_artifacts_ready() -> None:
    """
    Automatically generate synthetic data and train models on first launch
    if saved model artifacts are missing.
    """
    required_files = [
        XGB_MODEL_PATH,
        AE_MODEL_PATH,
        SCALER_PATH,
        METADATA_PATH,
        SCORED_DATA_PATH,
    ]
    if not all(Path(p).exists() for p in required_files):
        with st.spinner(
            "Initializing SentinelGuard: generating 6,000 banking transactions & training Cost-Sensitive XGBoost + Autoencoder..."
        ):
            if not Path(DEFAULT_DATA_PATH).exists():
                generate_transactions(output_path=DEFAULT_DATA_PATH)
            run_training_pipeline(data_path=DEFAULT_DATA_PATH)


@st.cache_resource(show_spinner=False)
def load_models_and_explainer() -> dict[str, Any]:
    """Load trained XGBoost, Autoencoder, preprocessor, metadata, and SHAP explainer."""
    xgb_model = joblib.load(XGB_MODEL_PATH)
    autoencoder = joblib.load(AE_MODEL_PATH)
    preprocessor = joblib.load(SCALER_PATH)
    metadata = joblib.load(METADATA_PATH)
    explainer = create_tree_explainer(xgb_model)
    return {
        "xgb_model": xgb_model,
        "autoencoder": autoencoder,
        "preprocessor": preprocessor,
        "metadata": metadata,
        "explainer": explainer,
    }


@st.cache_data(show_spinner=False)
def load_scored_transactions() -> pd.DataFrame:
    """Load pre-scored banking transactions dataset for fast interactive analytics."""
    return pd.read_csv(SCORED_DATA_PATH)


@st.cache_data(show_spinner=False)
def get_global_shap_data(_explainer: shap.TreeExplainer, _X_test_scaled: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
    """Compute and cache global SHAP summary values across the test split."""
    return compute_global_shap_summary(_explainer, _X_test_scaled, feature_names, max_samples=400)


# -----------------------------------------------------------------------------
# UI Helper Functions
# -----------------------------------------------------------------------------
def render_kpi_card(label: str, value: str, delta: str) -> None:
    """Render a styled FinTech KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(tier: str) -> str:
    """Return HTML badge corresponding to Low / Medium / High-Critical risk tier."""
    if tier == "High/Critical":
        return '<span class="risk-badge risk-high">● HIGH / CRITICAL RISK</span>'
    if tier == "Medium":
        return '<span class="risk-badge risk-medium">● MEDIUM RISK</span>'
    return '<span class="risk-badge risk-low">● LOW RISK</span>'


def build_risk_gauge(risk_score: float) -> go.Figure:
    """Build a Plotly 0-100 risk gauge chart with color-coded tiers."""
    bar_color = "#EF4444" if risk_score >= 70 else ("#F59E0B" if risk_score >= 40 else "#10B981")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={"suffix": " / 100", "font": {"size": 34, "color": "#F8FAFC"}},
            title={"text": "Unified SentinelGuard Risk Score", "font": {"size": 15, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#0F172A",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 40], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.20)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.24)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.78,
                    "value": risk_score,
                },
            },
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=275,
        margin=dict(l=20, r=20, t=45, b=15),
    )
    return fig


def build_shap_bar_chart(explanation_df: pd.DataFrame, title: str = "Real-Time SHAP Risk Drivers") -> go.Figure:
    """Build a horizontal directional SHAP impact chart (red increases risk, teal decreases)."""
    plot_df = explanation_df.sort_values("Abs_Impact", ascending=True).copy()
    colors = ["#EF4444" if val >= 0 else "#14B8A6" for val in plot_df["SHAP_Impact"]]

    fig = go.Figure(
        go.Bar(
            x=plot_df["SHAP_Impact"],
            y=plot_df["Display_Label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in plot_df["SHAP_Impact"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP Log-Odds Impact: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#94A3B8")
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        xaxis_title="SHAP Impact on Fraud Log-Odds (← Safer | Higher Risk →)",
        yaxis_title="",
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        height=340,
        margin=dict(l=10, r=45, t=45, b=35),
    )
    return fig


def score_single_transaction(
    tx_df: pd.DataFrame,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Run XGBoost, Autoencoder, Unified Risk Score, and SHAP explanation on one transaction."""
    preprocessor = artifacts["preprocessor"]
    xgb_model = artifacts["xgb_model"]
    autoencoder = artifacts["autoencoder"]
    metadata = artifacts["metadata"]
    explainer = artifacts["explainer"]

    X_scaled = preprocessor.transform(tx_df)
    fraud_prob = float(xgb_model.predict_proba(X_scaled)[0, 1])
    anomaly_arr, mse_arr = compute_anomaly_scores(
        autoencoder,
        X_scaled,
        metadata["mse_low"],
        metadata["mse_high"],
    )
    anomaly_score = float(anomaly_arr[0])
    recon_mse = float(mse_arr[0])
    risk_score = float(compute_unified_risk_score(fraud_prob, anomaly_score))
    risk_tier = assign_risk_tier(risk_score)

    shap_result = explain_single_transaction(
        explainer=explainer,
        preprocessor=preprocessor,
        transaction_df=tx_df,
        feature_names=metadata["feature_names"],
    )

    return {
        "fraud_prob": fraud_prob,
        "anomaly_score": anomaly_score,
        "recon_mse": recon_mse,
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "shap": shap_result,
    }


# -----------------------------------------------------------------------------
# Initialize Application State & Data
# -----------------------------------------------------------------------------
ensure_artifacts_ready()
artifacts = load_models_and_explainer()
df_scored = load_scored_transactions()
metrics = artifacts["metadata"]["metrics"]

# -----------------------------------------------------------------------------
# Sidebar Controls & Architecture Summary
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ SentinelGuard")
    st.caption("Banking Fraud Intelligence & Explainable Risk Scoring")
    st.markdown("---")
    st.markdown("### 🧠 Dual-Engine Architecture")
    st.markdown(
        f"""
        - **Supervised Engine:** Cost-Sensitive XGBoost (`scale_pos_weight={metrics['scale_pos_weight']}`)
        - **Unsupervised Engine:** Autoencoder (`MLPRegressor` reconstruction error)
        - **Explainability:** `shap.TreeExplainer`
        - **Risk Formula:** `75%` XGBoost Prob + `25%` Anomaly Score
        """
    )
    st.markdown("---")
    st.markdown("### 🚦 Risk Tier Policy")
    st.markdown(
        """
        - 🟢 **Low (0–39):** Auto-Approve
        - 🟡 **Medium (40–69):** Step-Up MFA / Review
        - 🔴 **High/Critical (70–100):** Block & Alert Queue
        """
    )
    st.markdown("---")
    if st.button("🔄 Retrain Pipeline on Fresh Data", use_container_width=True):
        with st.spinner("Regenerating synthetic transactions and retraining models..."):
            generate_transactions(output_path=DEFAULT_DATA_PATH)
            run_training_pipeline(data_path=DEFAULT_DATA_PATH)
            st.cache_data.clear()
            st.cache_resource.clear()
        st.rerun()

# -----------------------------------------------------------------------------
# Top Hero Banner
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🛡️ SentinelGuard: Banking Fraud Intelligence & Explainable Risk Scoring</div>
        <div class="hero-subtitle">
            Real-time cost-sensitive fraud detection, unsupervised anomaly scoring, and SHAP transaction-level explainability.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 4-Tab Dashboard Layout
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Executive Overview & KPIs",
        "⚡ Live Transaction Risk Simulator",
        "📈 Model Performance & Metrics",
        "🚨 High-Risk Alerts Queue",
    ]
)

# =============================================================================
# TAB 1: EXECUTIVE OVERVIEW & KPIs
# =============================================================================
with tab1:
    total_tx = len(df_scored)
    actual_fraud_df = df_scored[df_scored["Is_Fraud"] == 1]
    detected_fraud_df = df_scored[(df_scored["Is_Fraud"] == 1) & (df_scored["Risk_Score"] >= 40)]
    high_risk_alerts = df_scored[df_scored["Risk_Score"] >= 70]
    prevented_loss = float(detected_fraud_df["Amount"].sum())
    avg_risk = float(df_scored["Risk_Score"].mean())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Transactions Monitored",
            f"{total_tx:,}",
            f"Fraud Rate: {df_scored['Is_Fraud'].mean():.2%} ({len(actual_fraud_df)} cases)",
        )
    with k2:
        render_kpi_card(
            "Fraud Cases Intercepted",
            f"{len(detected_fraud_df):,} / {len(actual_fraud_df):,}",
            f"High/Critical Alerts: {len(high_risk_alerts):,}",
        )
    with k3:
        render_kpi_card(
            "Prevented Financial Loss",
            f"${prevented_loss:,.2f}",
            "Flagged Fraud Exposure (Risk ≥ 40)",
        )
    with k4:
        render_kpi_card(
            "Portfolio Avg Risk Score",
            f"{avg_risk:.1f} / 100",
            f"Fraud Avg: {actual_fraud_df['Risk_Score'].mean():.1f} | Legit Avg: {df_scored[df_scored['Is_Fraud']==0]['Risk_Score'].mean():.1f}",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        cat_stats = (
            df_scored.groupby("Merchant_Category", as_index=False)
            .agg(
                Total_Tx=("Transaction_ID", "count"),
                Fraud_Cases=("Is_Fraud", "sum"),
                Avg_Risk=("Risk_Score", "mean"),
            )
            .sort_values("Fraud_Cases", ascending=True)
        )
        cat_stats["Fraud_Rate_Pct"] = (cat_stats["Fraud_Cases"] / cat_stats["Total_Tx"]) * 100.0

        fig_cat = px.bar(
            cat_stats,
            x="Fraud_Cases",
            y="Merchant_Category",
            orientation="h",
            color="Fraud_Rate_Pct",
            color_continuous_scale="YlOrRd",
            text="Fraud_Cases",
            title="Fraud Distribution by Merchant Category",
            labels={
                "Fraud_Cases": "Fraudulent Transactions",
                "Merchant_Category": "Merchant Category",
                "Fraud_Rate_Pct": "Fraud Rate (%)",
            },
            template=PLOTLY_TEMPLATE,
        )
        fig_cat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.55)",
            height=410,
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with c2:
        df_plot = df_scored.copy()
        df_plot["Class"] = df_plot["Is_Fraud"].map({0: "Legitimate", 1: "Fraudulent"})
        fig_amt = px.histogram(
            df_plot,
            x="Amount",
            color="Class",
            nbins=55,
            barmode="overlay",
            log_y=True,
            color_discrete_map={"Legitimate": "#38BDF8", "Fraudulent": "#EF4444"},
            title="Transaction Amount Distribution (Log Scale)",
            labels={"Amount": "Transaction Amount ($)"},
            template=PLOTLY_TEMPLATE,
        )
        fig_amt.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.55)",
            height=410,
        )
        st.plotly_chart(fig_amt, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        tx_type_stats = (
            df_scored.groupby("Transaction_Type", as_index=False)
            .agg(Fraud_Cases=("Is_Fraud", "sum"), Avg_Risk=("Risk_Score", "mean"))
        )
        fig_type = px.bar(
            tx_type_stats,
            x="Transaction_Type",
            y="Fraud_Cases",
            color="Avg_Risk",
            color_continuous_scale="Tealrose",
            text="Fraud_Cases",
            title="Fraud Cases & Avg Risk by Channel",
            template=PLOTLY_TEMPLATE,
        )
        fig_type.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.55)",
            height=340,
        )
        st.plotly_chart(fig_type, use_container_width=True)

    with c4:
        tier_counts = (
            df_scored["Risk_Tier"]
            .value_counts()
            .reindex(["Low", "Medium", "High/Critical"], fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Risk_Tier", "Count"]
        fig_tier = px.pie(
            tier_counts,
            names="Risk_Tier",
            values="Count",
            hole=0.55,
            color="Risk_Tier",
            color_discrete_map={
                "Low": "#10B981",
                "Medium": "#F59E0B",
                "High/Critical": "#EF4444",
            },
            title="Portfolio Risk Tier Segmentation",
            template=PLOTLY_TEMPLATE,
        )
        fig_tier.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=340,
        )
        st.plotly_chart(fig_tier, use_container_width=True)


# =============================================================================
# TAB 2: LIVE TRANSACTION RISK SIMULATOR
# =============================================================================
with tab2:
    st.subheader("Interactive Fraud Scoring & Real-Time SHAP Simulator")
    st.caption(
        "Configure transaction parameters or load a realistic banking preset, then click **Analyze Risk** to inspect the dual-model score and SHAP attribution."
    )

    # Preset scenarios for effortless interactive demos
    if "sim_preset" not in st.session_state:
        st.session_state.sim_preset = {
            "amount": 2450.0,
            "merchant": "Crypto & Digital Assets",
            "tx_type": "Wire",
            "distance": 1450.0,
            "device": 0.18,
            "age": 45,
            "velocity": 7,
        }

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        if st.button("🟢 Preset: Routine Grocery POS", use_container_width=True):
            st.session_state.sim_preset = {
                "amount": 64.50,
                "merchant": "Grocery & Supermarkets",
                "tx_type": "POS",
                "distance": 4.2,
                "device": 0.94,
                "age": 1240,
                "velocity": 1,
            }
    with p_col2:
        if st.button("🟡 Preset: Unusual Travel Purchase", use_container_width=True):
            st.session_state.sim_preset = {
                "amount": 1150.0,
                "merchant": "Travel & Airlines",
                "tx_type": "Online",
                "distance": 480.0,
                "device": 0.56,
                "age": 310,
                "velocity": 3,
            }
    with p_col3:
        if st.button("🔴 Preset: High-Velocity Overseas Wire", use_container_width=True):
            st.session_state.sim_preset = {
                "amount": 4850.0,
                "merchant": "Crypto & Digital Assets",
                "tx_type": "Wire",
                "distance": 2150.0,
                "device": 0.14,
                "age": 28,
                "velocity": 9,
            }

    preset = st.session_state.sim_preset
    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        with st.form("risk_simulator_form"):
            st.markdown("#### Transaction Parameters")
            amount = st.slider("Transaction Amount ($)", 5.0, 15000.0, float(preset["amount"]), step=25.0)
            merchant_category = st.selectbox(
                "Merchant Category",
                MERCHANT_CATEGORIES,
                index=MERCHANT_CATEGORIES.index(preset["merchant"]),
            )
            tx_type = st.selectbox(
                "Transaction Type",
                TRANSACTION_TYPES,
                index=TRANSACTION_TYPES.index(preset["tx_type"]),
            )
            distance_km = st.slider(
                "Location Distance from Home (km)", 0.0, 5000.0, float(preset["distance"]), step=10.0
            )
            device_score = st.slider(
                "Device Trust Score (0 = Untrusted, 1 = Verified)",
                0.01,
                0.99,
                float(preset["device"]),
                step=0.01,
            )
            account_age = st.slider("Account Age (Days)", 1, 4000, int(preset["age"]), step=5)
            velocity_1h = st.slider("Velocity (Transactions in Last 1h)", 1, 20, int(preset["velocity"]), step=1)

            submitted = st.form_submit_button("🔍 Analyze Risk", type="primary", use_container_width=True)

        sim_input_df = pd.DataFrame(
            [
                {
                    "Amount": amount,
                    "Location_Distance_km": distance_km,
                    "Device_Score": device_score,
                    "Account_Age_Days": account_age,
                    "Velocity_1h": velocity_1h,
                    "Merchant_Category": merchant_category,
                    "Transaction_Type": tx_type,
                }
            ]
        )

        # Store latest simulation input so results persist cleanly across interactions
        if submitted or "last_sim_result" not in st.session_state:
            st.session_state.last_sim_result = score_single_transaction(sim_input_df, artifacts)
            st.session_state.last_sim_input = sim_input_df

    with right_col:
        res = st.session_state.last_sim_result
        st.markdown(f"#### Assessment Result &nbsp; {risk_badge_html(res['risk_tier'])}", unsafe_allow_html=True)

        g_col, m_col = st.columns([1.15, 1.0])
        with g_col:
            st.plotly_chart(build_risk_gauge(res["risk_score"]), use_container_width=True)
        with m_col:
            st.metric("XGBoost Fraud Probability", f"{res['fraud_prob']:.2%}")
            st.metric(
                "Autoencoder Anomaly Score",
                f"{res['anomaly_score']:.1f} / 100",
                help=f"Reconstruction MSE: {res['recon_mse']:.5f}",
            )
            st.metric("Reconstruction MSE", f"{res['recon_mse']:.5f}")
            st.info(
                f"Action Policy: **{'Block & Escalate' if res['risk_tier']=='High/Critical' else ('Step-Up Verification' if res['risk_tier']=='Medium' else 'Approve Transaction')}**"
            )

        shap_df = res["shap"]["explanation_df"]
        st.plotly_chart(build_shap_bar_chart(shap_df), use_container_width=True)

        # Plain-English top risk drivers summary
        top_up = shap_df[shap_df["SHAP_Impact"] > 0].head(3)
        top_down = shap_df[shap_df["SHAP_Impact"] < 0].head(2)
        driver_lines = []
        if not top_up.empty:
            up_str = ", ".join([f"**{r['Display_Label']}** (`{r['SHAP_Impact']:+.3f}`)" for _, r in top_up.iterrows()])
            driver_lines.append(f"🔺 **Risk Escalators:** {up_str}")
        if not top_down.empty:
            down_str = ", ".join([f"**{r['Display_Label']}** (`{r['SHAP_Impact']:+.3f}`)" for _, r in top_down.iterrows()])
            driver_lines.append(f"🛡️ **Mitigating Signals:** {down_str}")
        if driver_lines:
            st.markdown("  \n".join(driver_lines))


# =============================================================================
# TAB 3: MODEL PERFORMANCE & COST-SENSITIVE METRICS
# =============================================================================
with tab3:
    st.subheader("Cost-Sensitive Classification & Global Explainability")
    st.info(
        f"**Cost-Sensitive Learning Active:** Banking fraud is heavily imbalanced (~2% positive class). "
        f"XGBoost is trained with `scale_pos_weight = {metrics['scale_pos_weight']}`, penalizing missed fraud cases (False Negatives) ~{int(round(metrics['scale_pos_weight']))}× more than false alarms."
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Precision", f"{metrics['precision']:.2%}")
    m2.metric("Recall (Sensitivity)", f"{metrics['recall']:.2%}")
    m3.metric("F1-Score", f"{metrics['f1_score']:.2%}")
    m4.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    m5.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")

    st.markdown("<br>", unsafe_allow_html=True)
    perf_c1, perf_c2, perf_c3 = st.columns(3)

    with perf_c1:
        roc_data = metrics["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=roc_data["fpr"],
                y=roc_data["tpr"],
                mode="lines",
                name=f"XGBoost (AUC={metrics['roc_auc']:.4f})",
                line=dict(color="#38BDF8", width=3),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#64748B", dash="dash"),
            )
        )
        fig_roc.update_layout(
            title="ROC-AUC Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.55)",
            height=350,
            legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with perf_c2:
        pr_data = metrics["pr_curve"]
        fig_pr = go.Figure()
        fig_pr.add_trace(
            go.Scatter(
                x=pr_data["recall"],
                y=pr_data["precision"],
                mode="lines",
                name=f"PR Curve (AP={metrics['pr_auc']:.4f})",
                line=dict(color="#10B981", width=3),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.12)",
            )
        )
        fig_pr.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall",
            yaxis_title="Precision",
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.55)",
            height=350,
            legend=dict(yanchor="bottom", y=0.02, xanchor="left", x=0.02),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    with perf_c3:
        cm = np.array(metrics["confusion_matrix"])
        fig_cm, ax_cm = plt.subplots(figsize=(4.8, 3.8))
        fig_cm.patch.set_facecolor("#0A0F1E")
        ax_cm.set_facecolor("#0F172A")
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Legit", "Pred Fraud"],
            yticklabels=["Actual Legit", "Actual Fraud"],
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax_cm,
        )
        ax_cm.set_title("Test Set Confusion Matrix", color="#F8FAFC", fontsize=12, pad=10)
        ax_cm.tick_params(colors="#CBD5E1", labelsize=9)
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    st.markdown("---")
    st.markdown("### 🔍 Global SHAP Explainability (Feature Importance & Impact Distribution)")

    global_shap = get_global_shap_data(
        artifacts["explainer"],
        artifacts["metadata"]["X_test_scaled"],
        artifacts["metadata"]["feature_names"],
    )

    sh_col1, sh_col2 = st.columns(2)
    with sh_col1:
        imp_df = global_shap["importance_df"].head(12).sort_values("Mean_Abs_SHAP", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="Mean_Abs_SHAP",
            y="Feature",
            orientation="h",
            color="Mean_Abs_SHAP",
            color_continuous_scale="Blues",
            title="Global Feature Importance (Mean |SHAP|)",
            template=PLOTLY_TEMPLATE,
        )
        fig_imp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.55)",
            height=420,
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with sh_col2:
        # Render SHAP Beeswarm Summary Plot styled for dark FinTech UI
        plt.style.use("dark_background")
        fig_swarm = plt.figure(figsize=(6.8, 4.8))
        fig_swarm.patch.set_facecolor("#0A0F1E")
        shap.summary_plot(
            global_shap["shap_matrix"],
            features=global_shap["X_eval"],
            feature_names=global_shap["feature_names"],
            max_display=10,
            show=False,
        )
        ax_swarm = plt.gca()
        ax_swarm.set_facecolor("#0F172A")
        ax_swarm.set_title("Global SHAP Summary Plot (Beeswarm)", color="#F8FAFC", fontsize=12)
        ax_swarm.tick_params(colors="#CBD5E1", labelsize=9)
        ax_swarm.xaxis.label.set_color("#CBD5E1")
        plt.tight_layout()
        st.pyplot(fig_swarm)
        plt.close(fig_swarm)


# =============================================================================
# TAB 4: HIGH-RISK ALERTS QUEUE
# =============================================================================
with tab4:
    st.subheader("Flagged High-Risk Transaction Alerts Queue")
    st.caption("Filter suspicious transactions and select any alert for one-click SHAP forensic inspection.")

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        tier_filter = st.multiselect(
            "Risk Tier",
            ["High/Critical", "Medium", "Low"],
            default=["High/Critical", "Medium"],
        )
    with f2:
        cat_filter = st.multiselect(
            "Merchant Category",
            MERCHANT_CATEGORIES,
            default=MERCHANT_CATEGORIES,
        )
    with f3:
        type_filter = st.multiselect(
            "Transaction Type",
            TRANSACTION_TYPES,
            default=TRANSACTION_TYPES,
        )
    with f4:
        min_risk = st.slider("Minimum Risk Score", 0, 100, 50)

    filtered_alerts = (
        df_scored[
            (df_scored["Risk_Tier"].isin(tier_filter))
            & (df_scored["Merchant_Category"].isin(cat_filter))
            & (df_scored["Transaction_Type"].isin(type_filter))
            & (df_scored["Risk_Score"] >= min_risk)
        ]
        .sort_values("Risk_Score", ascending=False)
        .reset_index(drop=True)
    )

    st.markdown(f"**Showing {len(filtered_alerts):,} flagged transactions** matching current filters.")

    if filtered_alerts.empty:
        st.warning("No transactions match your active filters. Try lowering the Minimum Risk Score.")
    else:
        display_df = filtered_alerts[
            [
                "Transaction_ID",
                "Timestamp",
                "Amount",
                "Merchant_Category",
                "Transaction_Type",
                "Location_Distance_km",
                "Device_Score",
                "Velocity_1h",
                "Fraud_Probability",
                "Anomaly_Score",
                "Risk_Score",
                "Risk_Tier",
                "Is_Fraud",
            ]
        ].copy()
        display_df["Alert_Badge"] = display_df["Risk_Tier"].map(
            {"High/Critical": "🔴 High/Critical", "Medium": "🟡 Medium", "Low": "🟢 Low"}
        )

        # Interactive table with one-click row selection (falls back gracefully to selectbox)
        table_event = st.dataframe(
            display_df[
                [
                    "Transaction_ID",
                    "Alert_Badge",
                    "Risk_Score",
                    "Fraud_Probability",
                    "Anomaly_Score",
                    "Amount",
                    "Merchant_Category",
                    "Transaction_Type",
                    "Velocity_1h",
                    "Device_Score",
                    "Location_Distance_km",
                    "Timestamp",
                ]
            ].head(250),
            use_container_width=True,
            height=330,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "Risk_Score": st.column_config.ProgressColumn(
                    "Risk Score", min_value=0, max_value=100, format="%.1f"
                ),
                "Fraud_Probability": st.column_config.NumberColumn("XGB Prob", format="%.2%"),
                "Anomaly_Score": st.column_config.NumberColumn("Anomaly", format="%.1f"),
                "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            },
        )

        selected_rows = table_event.selection.rows if table_event and hasattr(table_event, "selection") else []
        top_ids = filtered_alerts["Transaction_ID"].head(250).tolist()
        default_idx = selected_rows[0] if selected_rows else 0

        st.markdown("---")
        insp_col1, insp_col2 = st.columns([1.0, 2.0])
        with insp_col1:
            selected_tx_id = st.selectbox(
                "🔎 Inspect Alert (Click a table row or choose Transaction ID)",
                options=top_ids,
                index=min(default_idx, len(top_ids) - 1),
            )
            tx_row = filtered_alerts[filtered_alerts["Transaction_ID"] == selected_tx_id].iloc[[0]]
            tx_meta = tx_row.iloc[0]

            st.markdown(f"### {tx_meta['Transaction_ID']} &nbsp; {risk_badge_html(tx_meta['Risk_Tier'])}", unsafe_allow_html=True)
            st.markdown(
                f"""
                - **Timestamp:** `{tx_meta['Timestamp']}`
                - **Amount:** `${tx_meta['Amount']:,.2f}`
                - **Merchant:** `{tx_meta['Merchant_Category']}`
                - **Channel:** `{tx_meta['Transaction_Type']}`
                - **Distance:** `{tx_meta['Location_Distance_km']:,.1f} km`
                - **Device Score:** `{tx_meta['Device_Score']:.3f}`
                - **Account Age:** `{int(tx_meta['Account_Age_Days']):,} days`
                - **1h Velocity:** `{int(tx_meta['Velocity_1h'])} tx/hr`
                - **Ground Truth Label:** `{'Confirmed Fraud' if int(tx_meta['Is_Fraud']) == 1 else 'Legitimate'}`
                """
            )

        with insp_col2:
            inspect_result = score_single_transaction(tx_row, artifacts)
            s1, s2, s3 = st.columns(3)
            s1.metric("Unified Risk Score", f"{inspect_result['risk_score']:.1f} / 100")
            s2.metric("XGBoost Probability", f"{inspect_result['fraud_prob']:.2%}")
            s3.metric("Autoencoder Anomaly", f"{inspect_result['anomaly_score']:.1f} / 100")

            st.plotly_chart(
                build_shap_bar_chart(
                    inspect_result["shap"]["explanation_df"],
                    title=f"SHAP Forensic Breakdown — {selected_tx_id}",
                ),
                use_container_width=True,
            )
