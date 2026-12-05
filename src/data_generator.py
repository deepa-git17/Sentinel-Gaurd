"""
SentinelGuard - Synthetic Banking Transaction Data Generator
============================================================
Generates a realistic banking transaction dataset (6,000 rows, ~2% fraud rate)
so the application works immediately out-of-the-box without external downloads.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

# Resolve project root using OS-agnostic pathlib
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "transactions.csv"

MERCHANT_CATEGORIES = [
    "Grocery & Supermarkets",
    "Electronics & Tech",
    "Travel & Airlines",
    "Dining & Restaurants",
    "Luxury & Jewelry",
    "Online Retail",
    "Crypto & Digital Assets",
    "Utilities & Telecom",
]

TRANSACTION_TYPES = ["Online", "POS", "ATM", "Wire"]


def generate_transactions(
    n_transactions: int = 6000,
    fraud_rate: float = 0.02,
    random_state: int = 42,
    output_path: Path | str | None = DEFAULT_DATA_PATH,
) -> pd.DataFrame:
    """
    Generate realistic synthetic banking transactions with subtle and strong fraud patterns.

    Parameters
    ----------
    n_transactions : int
        Total number of transactions to generate (default: 6000).
    fraud_rate : float
        Proportion of fraudulent transactions (default: 0.02 -> 120 fraud cases).
    random_state : int
        Random seed for reproducibility.
    output_path : Path | str | None
        Where to save the generated CSV. Pass None to skip saving to disk.

    Returns
    -------
    pd.DataFrame
        Generated banking transaction dataset.
    """
    rng = np.random.default_rng(random_state)

    n_fraud = int(round(n_transactions * fraud_rate))
    n_legit = n_transactions - n_fraud

    # Create binary target labels and shuffle later
    labels = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    # Generate timestamps spread over the last 30 days
    base_time = datetime(2026, 11, 1, 0, 0, 0)
    random_minutes_legit = rng.integers(0, 30 * 24 * 60, size=n_legit)
    # Fraud often clusters slightly more in late-night/off-peak hours, plus general spread
    random_minutes_fraud = rng.integers(0, 30 * 24 * 60, size=n_fraud)
    all_minutes = np.concatenate([random_minutes_legit, random_minutes_fraud])
    timestamps = [base_time + timedelta(minutes=int(m)) for m in all_minutes]

    # -------------------------------------------------------------------------
    # 1. Legitimate Transaction Distributions (realistic everyday banking)
    # -------------------------------------------------------------------------
    legit_merchant = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_legit,
        p=[0.24, 0.11, 0.08, 0.22, 0.03, 0.18, 0.02, 0.12],
    )
    legit_tx_type = rng.choice(
        TRANSACTION_TYPES,
        size=n_legit,
        p=[0.35, 0.45, 0.12, 0.08],
    )
    # Right-skewed lognormal amounts (mostly $15 - $400, occasional higher purchases)
    legit_amount = np.round(np.clip(rng.lognormal(mean=4.1, sigma=0.95, size=n_legit), 2.5, 6500.0), 2)
    # Usually close to home location (0 - 40 km, occasional travel)
    legit_distance = np.round(np.clip(rng.exponential(scale=18.0, size=n_legit), 0.1, 1200.0), 2)
    # High device trust score (0.65 - 0.99 mostly)
    legit_device_score = np.round(np.clip(rng.beta(a=9.0, b=1.6, size=n_legit), 0.15, 0.99), 3)
    # Established accounts (median ~2-3 years, some newer)
    legit_account_age = np.clip(rng.gamma(shape=2.5, scale=420.0, size=n_legit).astype(int), 15, 4500)
    # Low hourly transaction velocity (mostly 1-2 per hour)
    legit_velocity = np.clip(rng.poisson(lam=1.2, size=n_legit) + 1, 1, 8)

    # -------------------------------------------------------------------------
    # 2. Fraudulent Transaction Distributions (multi-archetype realistic fraud)
    #    Includes overlapping noise so models must learn genuine feature interactions.
    # -------------------------------------------------------------------------
    fraud_merchant = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_fraud,
        p=[0.04, 0.20, 0.14, 0.05, 0.18, 0.17, 0.19, 0.03],
    )
    fraud_tx_type = rng.choice(
        TRANSACTION_TYPES,
        size=n_fraud,
        p=[0.48, 0.12, 0.10, 0.30],
    )

    # Split fraud cases into 3 realistic archetypes:
    # (a) High-value account takeover / wire fraud
    # (b) High-velocity card-testing / rapid online bursts
    # (c) Distant / untrusted device anomalous purchases
    archetypes = rng.choice([0, 1, 2], size=n_fraud, p=[0.40, 0.35, 0.25])

    fraud_amount = np.zeros(n_fraud)
    fraud_distance = np.zeros(n_fraud)
    fraud_device_score = np.zeros(n_fraud)
    fraud_account_age = np.zeros(n_fraud, dtype=int)
    fraud_velocity = np.zeros(n_fraud, dtype=int)

    for i, arch in enumerate(archetypes):
        if arch == 0:  # High-value takeover / wire
            fraud_amount[i] = np.round(np.clip(rng.lognormal(mean=7.3, sigma=0.75), 350.0, 18500.0), 2)
            fraud_distance[i] = np.round(np.clip(rng.exponential(scale=380.0) + 40.0, 10.0, 4500.0), 2)
            fraud_device_score[i] = np.round(np.clip(rng.beta(a=2.2, b=5.5), 0.03, 0.78), 3)
            fraud_account_age[i] = int(np.clip(rng.gamma(shape=1.5, scale=260.0), 5, 3500))
            fraud_velocity[i] = int(np.clip(rng.poisson(lam=3.5) + 1, 1, 14))
        elif arch == 1:  # Rapid velocity burst / card testing
            fraud_amount[i] = np.round(np.clip(rng.lognormal(mean=5.1, sigma=0.9), 20.0, 4200.0), 2)
            fraud_distance[i] = np.round(np.clip(rng.exponential(scale=120.0), 1.0, 2800.0), 2)
            fraud_device_score[i] = np.round(np.clip(rng.beta(a=2.5, b=4.5), 0.05, 0.85), 3)
            fraud_account_age[i] = int(np.clip(rng.gamma(shape=1.2, scale=180.0), 2, 2800))
            fraud_velocity[i] = int(np.clip(rng.poisson(lam=7.5) + 3, 4, 22))
        else:  # Subtle distant / spoofed device fraud
            fraud_amount[i] = np.round(np.clip(rng.lognormal(mean=6.0, sigma=0.8), 80.0, 7500.0), 2)
            fraud_distance[i] = np.round(np.clip(rng.exponential(scale=650.0) + 120.0, 35.0, 6000.0), 2)
            fraud_device_score[i] = np.round(np.clip(rng.beta(a=1.8, b=6.0), 0.02, 0.65), 3)
            fraud_account_age[i] = int(np.clip(rng.gamma(shape=1.1, scale=120.0), 1, 2000))
            fraud_velocity[i] = int(np.clip(rng.poisson(lam=2.5) + 1, 1, 10))

    # Combine legitimate and fraudulent cohorts
    df = pd.DataFrame(
        {
            "Timestamp": timestamps,
            "Amount": np.concatenate([legit_amount, fraud_amount]),
            "Merchant_Category": np.concatenate([legit_merchant, fraud_merchant]),
            "Transaction_Type": np.concatenate([legit_tx_type, fraud_tx_type]),
            "Location_Distance_km": np.concatenate([legit_distance, fraud_distance]),
            "Device_Score": np.concatenate([legit_device_score, fraud_device_score]),
            "Account_Age_Days": np.concatenate([legit_account_age, fraud_account_age]),
            "Velocity_1h": np.concatenate([legit_velocity, fraud_velocity]),
            "Is_Fraud": labels,
        }
    )

    # Sort chronologically and assign clean sequential Transaction_IDs
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df.insert(0, "Transaction_ID", [f"TXN-{100001 + idx}" for idx in range(len(df))])
    df["Timestamp"] = df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


if __name__ == "__main__":
    generated_df = generate_transactions()
    fraud_count = int(generated_df["Is_Fraud"].sum())
    print(
        f"Generated {len(generated_df):,} transactions "
        f"({fraud_count} fraud cases, {fraud_count / len(generated_df):.2%} rate) "
        f"-> {DEFAULT_DATA_PATH}"
    )
