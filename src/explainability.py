"""
SentinelGuard - Explainable AI (SHAP) Module
============================================
Integrates SHAP (SHapley Additive exPlanations) using `shap.TreeExplainer`
on the trained XGBoost fraud classifier to deliver:
1. Global feature importance & summary data across test transactions.
2. Per-transaction local explanations (waterfall / directional bar breakdowns)
   showing exactly which features pushed fraud risk up or down.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier

from src.train_pipeline import FEATURE_COLUMNS


def create_tree_explainer(xgb_model: XGBClassifier) -> shap.TreeExplainer:
    """Create a SHAP TreeExplainer bound to the trained XGBoost classifier."""
    return shap.TreeExplainer(xgb_model)


def _extract_positive_shap_values(shap_output: np.ndarray | list) -> np.ndarray:
    """
    Normalize SHAP output shape across SHAP/XGBoost versions so we always
    return a 2D array (n_samples, n_features) for the positive fraud class.
    """
    if isinstance(shap_output, list):
        arr = np.asarray(shap_output[-1])
    else:
        arr = np.asarray(shap_output)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    return arr


def _extract_base_value(explainer: shap.TreeExplainer) -> float:
    """Safely extract scalar expected base value (log-odds) from TreeExplainer."""
    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        return float(np.asarray(expected).ravel()[-1])
    return float(expected)


def compute_global_shap_summary(
    explainer: shap.TreeExplainer,
    X_sample_scaled: np.ndarray,
    feature_names: list[str],
    max_samples: int = 400,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Compute global SHAP values and mean absolute feature importance
    over a representative sample of transactions.
    """
    if len(X_sample_scaled) > max_samples:
        rng = np.random.default_rng(random_state)
        indices = rng.choice(len(X_sample_scaled), size=max_samples, replace=False)
        X_eval = X_sample_scaled[indices]
    else:
        X_eval = X_sample_scaled

    raw_shap = explainer.shap_values(X_eval)
    shap_matrix = _extract_positive_shap_values(raw_shap)

    mean_abs_importance = np.mean(np.abs(shap_matrix), axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Mean_Abs_SHAP": np.round(mean_abs_importance, 4),
            }
        )
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "importance_df": importance_df,
        "shap_matrix": shap_matrix,
        "X_eval": X_eval,
        "feature_names": feature_names,
        "base_value": _extract_base_value(explainer),
    }


def explain_single_transaction(
    explainer: shap.TreeExplainer,
    preprocessor: ColumnTransformer,
    transaction_df: pd.DataFrame,
    feature_names: list[str],
    top_n: int = 10,
) -> dict[str, Any]:
    """
    Compute per-transaction SHAP explanation for a single transaction row.

    Aggregates one-hot encoded categorical columns back into readable
    feature-level contributions alongside numeric features so explanations
    are intuitive for fraud analysts and stakeholders.
    """
    tx_input = transaction_df[FEATURE_COLUMNS].iloc[[0]]
    X_scaled = preprocessor.transform(tx_input)

    raw_shap = explainer.shap_values(X_scaled)
    shap_vec = _extract_positive_shap_values(raw_shap)[0]
    base_value = _extract_base_value(explainer)

    # Map one-hot encoded columns back to original feature names for clean display
    raw_row = tx_input.iloc[0]
    grouped_contributions: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    grouped_values: dict[str, str] = {
        "Amount": f"${float(raw_row['Amount']):,.2f}",
        "Location_Distance_km": f"{float(raw_row['Location_Distance_km']):,.1f} km",
        "Device_Score": f"{float(raw_row['Device_Score']):.2f}",
        "Account_Age_Days": f"{int(raw_row['Account_Age_Days']):,} days",
        "Velocity_1h": f"{int(raw_row['Velocity_1h'])} tx/hr",
        "Merchant_Category": str(raw_row["Merchant_Category"]),
        "Transaction_Type": str(raw_row["Transaction_Type"]),
    }

    for fname, sval in zip(feature_names, shap_vec):
        if fname.startswith("Merchant_Category_"):
            grouped_contributions["Merchant_Category"] += float(sval)
        elif fname.startswith("Transaction_Type_"):
            grouped_contributions["Transaction_Type"] += float(sval)
        elif fname in grouped_contributions:
            grouped_contributions[fname] += float(sval)

    # Build clean per-feature dataframe sorted by absolute impact
    rows = []
    for feat, contrib in grouped_contributions.items():
        rows.append(
            {
                "Feature": feat,
                "Display_Label": f"{feat} = {grouped_values[feat]}",
                "Value": grouped_values[feat],
                "SHAP_Impact": round(contrib, 4),
                "Abs_Impact": abs(contrib),
                "Direction": "Increases Risk" if contrib >= 0 else "Decreases Risk",
            }
        )

    explanation_df = (
        pd.DataFrame(rows)
        .sort_values("Abs_Impact", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    # Raw encoded feature breakdown is also returned for detailed waterfall plots
    raw_encoded_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "SHAP_Impact": np.round(shap_vec, 4),
                "Abs_Impact": np.abs(shap_vec),
            }
        )
        .sort_values("Abs_Impact", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return {
        "base_value": base_value,
        "prediction_log_odds": float(base_value + np.sum(shap_vec)),
        "explanation_df": explanation_df,
        "raw_encoded_df": raw_encoded_df,
        "shap_vector": shap_vec,
    }
