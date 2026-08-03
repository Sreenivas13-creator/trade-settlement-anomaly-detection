"""
predict.py

Batch prediction: scores all trades in the sample dataset with the trained
Isolation Forest model and writes flagged anomalies to
outputs/flagged_trade_anomalies.csv.

Workflow step: batch prediction output.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_and_prepare
from simple_ml import load
from utils import MODEL_PATH, OUTPUT_DIR
from evaluate import scores_to_anomaly_probability


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, X, scaler = load_and_prepare()
    model = load(MODEL_PATH)

    raw_pred = model.predict(X)  # 1 = normal, -1 = anomaly
    predicted_anomaly = (raw_pred == -1).astype(int)
    anomaly_score = scores_to_anomaly_probability(model, X)

    result_df = df.copy()
    result_df["predicted_anomaly"] = predicted_anomaly
    result_df["anomaly_score"] = anomaly_score

    flagged = result_df[result_df["predicted_anomaly"] == 1].sort_values(
        "anomaly_score", ascending=False
    )

    cols = [
        "trade_id", "trade_date", "trade_amount", "settlement_delay_hours",
        "break_count", "counterparty_score", "trade_type", "region",
        "anomaly_score", "is_anomaly",
    ]
    out_path = os.path.join(OUTPUT_DIR, "flagged_trade_anomalies.csv")
    flagged[cols].to_csv(out_path, index=False)

    print(f"Scored {len(df)} trades.")
    print(f"Flagged {len(flagged)} trades as anomalous ({len(flagged) / len(df):.2%}).")
    print(f"Saved flagged anomalies to {out_path}")


if __name__ == "__main__":
    main()
