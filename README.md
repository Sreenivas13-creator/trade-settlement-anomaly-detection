# Trade Settlement Anomaly Detection

Anomaly detection project for identifying unusual or high-risk trade settlements using an Isolation Forest model on synthetic trade settlement data.

## Business Problem

Operations and post-trade teams need to quickly identify trades with abnormal settlement behavior (excessive delays, repeated breaks, weak counterparty quality, or outsized notional) before they escalate into settlement failures.

## Tools

Python, Pandas, NumPy — Isolation Forest (Liu, Ting & Zhou, 2008) and StandardScaler are implemented from scratch in `src/simple_ml.py`, so the pipeline has no scikit-learn/joblib dependency and runs anywhere Pandas/NumPy/Matplotlib are available. Model persistence uses Python's built-in `pickle` behind a small `dump`/`load` API that mirrors joblib's.

## Features Used

- `trade_amount`
- `settlement_delay_hours`
- `break_count`
- `counterparty_score`
- `trade_type_encoded`
- `region_encoded`

## Model

Isolation Forest (unsupervised anomaly detection)

## Workflow

1. Ingestion from CSV
2. Validation (schema checks, drop invalid rows)
3. Feature engineering (log-transform trade amount, standard scaling)
4. Train/test split
5. Isolation Forest training
6. Evaluation (precision, recall, F1, ROC-AUC, confusion matrix)
7. Model persistence with joblib
8. Batch prediction output

## Project Structure

```
trade-settlement-anomaly-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── data/
│   └── sample_trade_settlements.csv
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── utils.py
│   └── simple_ml.py
├── outputs/
│   ├── metrics.txt
│   ├── flagged_trade_anomalies.csv
│   ├── confusion_matrix.png
│   └── roc_curve.png
└── tests/
    └── test_preprocess.py
```

## How to Run

```bash
pip install -r requirements.txt

# 1. Preprocess (also auto-generates data/sample_trade_settlements.csv if missing)
python src/preprocess.py

# 2. Train the Isolation Forest model
python src/train_model.py

# 3. Evaluate on the held-out test split
python src/evaluate.py

# 4. Run batch prediction over the full dataset
python src/predict.py
```

Run tests with:

```bash
python tests/test_preprocess.py
# or, if pytest is available in your environment:
pytest tests/
```

## Results

From the most recent run against 3,000 synthetic trade settlements (5% injected anomalies, 30% held out for evaluation):

- **Precision:** 0.978
- **Recall:** 1.000
- **F1 Score:** 0.989
- **ROC-AUC:** 1.000
- **Confusion matrix (test set):** [[854, 1], [0, 45]] (TN, FP / FN, TP)
- **Trades flagged anomalous in full batch prediction:** 151 / 3,000 (5.03%)

The Isolation Forest cleanly separates the injected anomalies (large trades, long settlement delays, high break counts, weak counterparty scores) from normal trade activity — the synthetic anomaly population is well-separated enough that the model achieves near-perfect recall with only one false positive on the held-out test set. Exact metrics vary slightly between runs since the underlying dataset is randomly generated. All 4 unit tests pass.
