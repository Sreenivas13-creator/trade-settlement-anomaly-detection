import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_trade_settlements.csv"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA_PATH)
    features = ["trade_amount", "settlement_delay_hours", "break_count", "counterparty_score"]
    X = StandardScaler().fit_transform(df[features])
    model = IsolationForest(contamination=0.06, random_state=42)
    df["is_anomaly"] = (model.fit_predict(X) == -1).astype(int)
    df[df["is_anomaly"] == 1].to_csv(OUTPUT_DIR / "flagged_trade_anomalies.csv", index=False)
    print(df["is_anomaly"].value_counts())
if __name__ == "__main__": main()
