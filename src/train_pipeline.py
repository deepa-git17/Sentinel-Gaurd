"""
SentinelGuard - Cost-Sensitive ML & Anomaly Detection Training Pipeline
=======================================================================
Trains two complementary models on banking transactions:
1. Supervised XGBoost Classifier with `scale_pos_weight` (cost-sensitive learning
   to heavily penalize false negatives on imbalanced ~2% fraud data).
2. Unsupervised Autoencoder (Scikit-Learn MLPRegressor) trained exclusively on
   normal transactions to compute reconstruction error as an Anomaly Score.

Outputs a unified Risk Score (0-100) with tiers:
- Low: 0-39
- Medium: 40-69
- High/Critical: 70-100
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data_generator import (
    DEFAULT_DATA_PATH,
    MERCHANT_CATEGORIES,
    TRANSACTION_TYPES,
    generate_transactions,
)

# OS-agnostic project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

XGB_MODEL_PATH = MODELS_DIR / "xgboost_model.joblib"
AE_MODEL_PATH = MODELS_DIR / "autoencoder_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.joblib"
METRICS_JSON_PATH = MODELS_DIR / "metrics.json"
SCORED_DATA_PATH = DATA_DIR / "scored_transactions.csv"

NUMERIC_FEATURES = [
    "Amount",
    "Location_Distance_km",
    "Device_Score",
    "Account_Age_Days",
    "Velocity_1h",
]
CATEGORICAL_FEATURES = ["Merchant_Category", "Transaction_Type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def assign_risk_tier(risk_score: float) -> str:
    """Map a 0-100 risk score into an actionable SentinelGuard risk tier."""
    if risk_score >= 70.0:
        return "High/Critical"
    if risk_score >= 40.0:
        return "Medium"
    return "Low"


def build_preprocessor() -> ColumnTransformer:
    """
    Create a preprocessing pipeline that scales numeric features and
    one-hot encodes categorical columns with fixed category order.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    categories=[MERCHANT_CATEGORIES, TRANSACTION_TYPES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return clean human-readable feature names matching transformed columns."""
    raw_names = preprocessor.get_feature_names_out()
    clean_names = []
    for name in raw_names:
        # Strip sklearn transformer prefixes ("num__", "cat__") for readability
        if "__" in name:
            clean_names.append(name.split("__", 1)[1])
        else:
            clean_names.append(name)
    return clean_names


def compute_anomaly_scores(
    autoencoder: MLPRegressor,
    X_scaled: np.ndarray,
    mse_low: float,
    mse_high: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Autoencoder reconstruction MSE and normalize it to a 0-100 Anomaly Score.
    Higher reconstruction error means the transaction deviates from normal behavior.
    """
    reconstructed = autoencoder.predict(X_scaled)
    mse = np.mean(np.square(X_scaled - reconstructed), axis=1)

    denom = max(mse_high - mse_low, 1e-8)
    normalized = np.clip((mse - mse_low) / denom, 0.0, 1.0) * 100.0
    return np.round(normalized, 2), np.round(mse, 6)


def compute_unified_risk_score(
    fraud_prob: np.ndarray | float,
    anomaly_score: np.ndarray | float,
    xgb_weight: float = 0.75,
    ae_weight: float = 0.25,
) -> np.ndarray | float:
    """
    Combine supervised XGBoost fraud probability (0-1) and unsupervised
    Autoencoder anomaly score (0-100) into a single 0-100 Risk Score.
    """
    combined = xgb_weight * (np.asarray(fraud_prob) * 100.0) + ae_weight * np.asarray(anomaly_score)
    return np.round(np.clip(combined, 0.0, 100.0), 2)


def run_training_pipeline(
    data_path: Path | str = DEFAULT_DATA_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Execute the full training, evaluation, and artifact-saving pipeline.
    Generates synthetic data automatically if the CSV does not yet exist.
    """
    data_file = Path(data_path)
    if not data_file.exists():
        df = generate_transactions(output_path=data_file, random_state=random_state)
    else:
        df = pd.read_csv(data_file)

    X = df[FEATURE_COLUMNS].copy()
    y = df["Is_Fraud"].astype(int).values

    # Stratified split keeps the ~2% fraud ratio identical in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )

    # Fit scaler + one-hot encoder strictly on training data to prevent leakage
    preprocessor = build_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor)

    # -------------------------------------------------------------------------
    # 1. Cost-Sensitive XGBoost Classifier
    #    scale_pos_weight = (count of negative class) / (count of positive class)
    # -------------------------------------------------------------------------
    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = round(neg_count / pos_count, 2)

    xgb_model = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=random_state,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_scaled, y_train)

    # -------------------------------------------------------------------------
    # 2. Unsupervised Autoencoder (MLPRegressor trained ONLY on normal cases)
    #    Bottleneck architecture (17 -> 12 -> 5 -> 12 -> 17) learns normal patterns.
    # -------------------------------------------------------------------------
    X_train_normal = X_train_scaled[y_train == 0]
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(12, 5, 12),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=150,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=random_state,
    )
    autoencoder.fit(X_train_normal, X_train_normal)

    # Calibrate reconstruction MSE bounds using normal training distribution
    normal_recon = autoencoder.predict(X_train_normal)
    normal_mse = np.mean(np.square(X_train_normal - normal_recon), axis=1)
    mse_low = float(np.percentile(normal_mse, 5))
    mse_high = float(np.percentile(normal_mse, 99.5) * 2.5)

    # -------------------------------------------------------------------------
    # 3. Evaluate on Hold-out Test Set
    # -------------------------------------------------------------------------
    y_test_prob = xgb_model.predict_proba(X_test_scaled)[:, 1]
    y_test_pred = (y_test_prob >= 0.5).astype(int)

    test_anomaly_scores, _ = compute_anomaly_scores(autoencoder, X_test_scaled, mse_low, mse_high)
    test_risk_scores = compute_unified_risk_score(y_test_prob, test_anomaly_scores)

    precision = float(precision_score(y_test, y_test_pred, zero_division=0))
    recall = float(recall_score(y_test, y_test_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_test_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_test_prob))
    pr_auc = float(average_precision_score(y_test, y_test_prob))
    cm = confusion_matrix(y_test, y_test_pred).tolist()

    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_test_prob)
    pr_curve_auc = float(auc(pr_recall, pr_precision))

    # -------------------------------------------------------------------------
    # 4. Score Full Dataset for Dashboard KPIs & High-Risk Alerts Queue
    # -------------------------------------------------------------------------
    X_all_scaled = preprocessor.transform(X)
    all_probs = xgb_model.predict_proba(X_all_scaled)[:, 1]
    all_preds = (all_probs >= 0.5).astype(int)
    all_anomaly, all_mse = compute_anomaly_scores(autoencoder, X_all_scaled, mse_low, mse_high)
    all_risk_scores = compute_unified_risk_score(all_probs, all_anomaly)

    scored_df = df.copy()
    scored_df["Fraud_Probability"] = np.round(all_probs, 4)
    scored_df["Predicted_Fraud"] = all_preds
    scored_df["Anomaly_Score"] = all_anomaly
    scored_df["Reconstruction_MSE"] = all_mse
    scored_df["Risk_Score"] = all_risk_scores
    scored_df["Risk_Tier"] = [assign_risk_tier(score) for score in all_risk_scores]

    # Save models, preprocessor, metadata, metrics, and scored transactions
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(xgb_model, XGB_MODEL_PATH)
    joblib.dump(autoencoder, AE_MODEL_PATH)
    joblib.dump(preprocessor, SCALER_PATH)

    metrics_payload: dict[str, Any] = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_fraud_count": int(y_test.sum()),
        "scale_pos_weight": float(scale_pos_weight),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "pr_curve_auc": round(pr_curve_auc, 4),
        "confusion_matrix": cm,
        "roc_curve": {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
        },
        "pr_curve": {
            "precision": [round(float(v), 4) for v in pr_precision],
            "recall": [round(float(v), 4) for v in pr_recall],
        },
        "avg_test_risk_fraud": round(float(test_risk_scores[y_test == 1].mean()), 2),
        "avg_test_risk_legit": round(float(test_risk_scores[y_test == 0].mean()), 2),
    }

    metadata_payload: dict[str, Any] = {
        "feature_names": feature_names,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "mse_low": mse_low,
        "mse_high": mse_high,
        "metrics": metrics_payload,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
    }

    joblib.dump(metadata_payload, METADATA_PATH)
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    scored_df.to_csv(SCORED_DATA_PATH, index=False)

    return metrics_payload


if __name__ == "__main__":
    results = run_training_pipeline()
    print("SentinelGuard Training Complete:")
    print(f"  scale_pos_weight : {results['scale_pos_weight']}")
    print(f"  Precision        : {results['precision']:.4f}")
    print(f"  Recall           : {results['recall']:.4f}")
    print(f"  F1-Score         : {results['f1_score']:.4f}")
    print(f"  ROC-AUC          : {results['roc_auc']:.4f}")
    print(f"  PR-AUC           : {results['pr_auc']:.4f}")
    print(f"  Confusion Matrix : {results['confusion_matrix']}")
