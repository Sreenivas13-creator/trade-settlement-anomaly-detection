"""
utils.py

Shared utilities for the trade settlement anomaly detection pipeline:
- path constants
- synthetic data generation
- feature column definitions
"""
import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DATA_PATH = os.path.join(DATA_DIR, "sample_trade_settlements.csv")
MODEL_PATH = os.path.join(OUTPUT_DIR, "isolation_forest_model.joblib")
SCALER_PATH = os.path.join(OUTPUT_DIR, "feature_scaler.joblib")

RAW_FEATURES = [
    "trade_amount",
    "settlement_delay_hours",
    "break_count",
    "counterparty_score",
    "trade_type_encoded",
    "region_encoded",
]

TRADE_TYPES = ["Equity", "FixedIncome", "FX", "Derivative", "Repo"]
REGIONS = ["NA", "EMEA", "APAC", "LATAM"]

N_ROWS = 3000
ANOMALY_FRACTION = 0.05
RANDOM_SEED = 99


def generate_sample_data(n_rows: int = N_ROWS, anomaly_fraction: float = ANOMALY_FRACTION,
                          seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a synthetic trade settlement dataset with a small fraction of
    injected anomalies (unusually large settlement delays, high break counts,
    low counterparty scores, and/or outsized trade amounts)."""
    rng = np.random.default_rng(seed)
    n_anomalies = int(n_rows * anomaly_fraction)
    n_normal = n_rows - n_anomalies

    trade_ids = [f"TRD{200000 + i}" for i in range(n_rows)]
    trade_types = rng.choice(TRADE_TYPES, size=n_rows)
    regions = rng.choice(REGIONS, size=n_rows)

    trade_type_encoded = pd.Series(trade_types).map({t: i for i, t in enumerate(TRADE_TYPES)}).values
    region_encoded = pd.Series(regions).map({r: i for i, r in enumerate(REGIONS)}).values

    # Normal population
    normal_trade_amount = rng.lognormal(mean=11.5, sigma=1.0, size=n_normal)
    normal_delay = np.clip(rng.normal(4, 2.5, n_normal), 0, 24)
    normal_breaks = rng.poisson(0.3, n_normal)
    normal_counterparty_score = np.clip(rng.normal(80, 10, n_normal), 0, 100)

    # Anomalous population: larger trades, longer delays, more breaks, worse counterparty scores
    anomaly_trade_amount = rng.lognormal(mean=14.5, sigma=1.3, size=n_anomalies)
    anomaly_delay = np.clip(rng.normal(48, 20, n_anomalies), 12, 200)
    anomaly_breaks = rng.poisson(4, n_anomalies) + 1
    anomaly_counterparty_score = np.clip(rng.normal(35, 15, n_anomalies), 0, 100)

    trade_amount = np.concatenate([normal_trade_amount, anomaly_trade_amount])
    settlement_delay_hours = np.concatenate([normal_delay, anomaly_delay])
    break_count = np.concatenate([normal_breaks, anomaly_breaks])
    counterparty_score = np.concatenate([normal_counterparty_score, anomaly_counterparty_score])
    is_anomaly = np.concatenate([np.zeros(n_normal), np.ones(n_anomalies)]).astype(int)

    # shuffle everything together so anomalies are interspersed
    perm = rng.permutation(n_rows)
    trade_amount = np.round(trade_amount[perm], 2)
    settlement_delay_hours = np.round(settlement_delay_hours[perm], 2)
    break_count = break_count[perm]
    counterparty_score = np.round(counterparty_score[perm], 2)
    is_anomaly = is_anomaly[perm]

    trade_dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_rows)

    df = pd.DataFrame({
        "trade_id": trade_ids,
        "trade_date": trade_dates,
        "trade_amount": trade_amount,
        "settlement_delay_hours": settlement_delay_hours,
        "break_count": break_count,
        "counterparty_score": counterparty_score,
        "trade_type": trade_types,
        "trade_type_encoded": trade_type_encoded,
        "region": regions,
        "region_encoded": region_encoded,
        "is_anomaly": is_anomaly,
    })
    return df


def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
