"""
preprocess.py

Ingestion, validation, and feature engineering for the trade settlement
anomaly detection pipeline.

Workflow step: ingestion from CSV -> validation -> feature engineering.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simple_ml import StandardScaler
from utils import DATA_PATH, RAW_FEATURES, generate_sample_data, ensure_dirs


REQUIRED_COLUMNS = [
    "trade_id", "trade_amount", "settlement_delay_hours", "break_count",
    "counterparty_score", "trade_type_encoded", "region_encoded",
]


def ingest_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load trade settlement data from CSV. If the file does not exist yet,
    generate the synthetic sample dataset first."""
    if not os.path.exists(path):
        ensure_dirs()
        df = generate_sample_data()
        df.to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["trade_date"])


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema and basic data quality; drop invalid rows."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    df = df[df["trade_amount"] > 0]
    df = df[df["settlement_delay_hours"] >= 0]
    df = df[df["break_count"] >= 0]
    df = df[df["counterparty_score"].between(0, 100)]
    after = len(df)
    if after < before:
        print(f"[validate_data] Dropped {before - after} invalid rows during validation.")
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame):
    """Build the model feature matrix from raw trade settlement fields.
    Returns (df_with_features, feature_matrix, scaler)."""
    df = df.copy()

    # Log-transform trade_amount to reduce skew before scaling
    df["trade_amount_log"] = np.log1p(df["trade_amount"])

    feature_frame = df[[
        "trade_amount_log", "settlement_delay_hours", "break_count",
        "counterparty_score", "trade_type_encoded", "region_encoded",
    ]].copy()
    feature_frame.columns = [
        "trade_amount", "settlement_delay_hours", "break_count",
        "counterparty_score", "trade_type_encoded", "region_encoded",
    ]

    scaler = StandardScaler()
    X = scaler.fit_transform(feature_frame)

    return df, X, scaler


def load_and_prepare(path: str = DATA_PATH):
    """Full preprocessing pipeline: ingest -> validate -> engineer features."""
    df = ingest_data(path)
    df = validate_data(df)
    df, X, scaler = engineer_features(df)
    return df, X, scaler


if __name__ == "__main__":
    df, X, scaler = load_and_prepare()
    print(f"Loaded and prepared {len(df)} trade records.")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Anomaly rate in ground-truth labels: {df['is_anomaly'].mean():.2%}")
