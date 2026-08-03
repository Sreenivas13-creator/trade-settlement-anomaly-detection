"""
train_model.py

Trains an Isolation Forest model to detect anomalous trade settlements.

Workflow step: train/test split -> Isolation Forest -> joblib save.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_and_prepare
from simple_ml import IsolationForest, train_test_split, dump
from utils import MODEL_PATH, SCALER_PATH, ensure_dirs, ANOMALY_FRACTION


def train_isolation_forest(X_train, contamination: float = ANOMALY_FRACTION) -> IsolationForest:
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def main():
    ensure_dirs()
    df, X, scaler = load_and_prepare()

    all_idx = np.arange(len(df))
    _, _, train_idx, test_idx = train_test_split(
        all_idx, test_size=0.3, random_state=42, stratify=df["is_anomaly"].to_numpy()
    )
    X_train, X_test = X[train_idx], X[test_idx]

    model = train_isolation_forest(X_train)

    dump(model, MODEL_PATH)
    dump(scaler, SCALER_PATH)
    dump({"train_idx": train_idx, "test_idx": test_idx}, os.path.join(
        os.path.dirname(MODEL_PATH), "train_test_split.joblib"
    ))

    print(f"Trained IsolationForest on {len(X_train)} training samples.")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved scaler to {SCALER_PATH}")
    print(f"Held out {len(X_test)} samples for evaluation.")


if __name__ == "__main__":
    main()
