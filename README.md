# Trade Settlement Anomaly Detection

## Overview
This project identifies anomalous financial trade settlement transactions using Python and Machine Learning. It simulates how a financial institution can flag unusual settlement delays, high transaction amounts, repeated breaks, and weak counterparty scores before they create operational or financial risk.

## Business Problem
Trade settlement issues can cause failed settlements, reconciliation breaks, regulatory risk, and financial loss. Manual monitoring is difficult when transaction volume is high. This project builds a repeatable anomaly detection workflow to help prioritize suspicious settlement records for review.

## Solution
The pipeline performs:
- Data ingestion from CSV
- Data validation
- Feature engineering
- Train/test split
- Isolation Forest anomaly detection
- Evaluation using precision, recall, F1-score, ROC-AUC, and confusion matrix
- Model saving with Joblib
- Batch prediction output

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Project Structure
```text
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
│   └── utils.py
├── outputs/
│   ├── metrics.txt
│   ├── flagged_trade_anomalies.csv
│   ├── confusion_matrix.png
│   └── roc_curve.png
└── tests/
    └── test_preprocess.py
```

## Machine Learning Workflow
```text
Raw Trade Data
      ↓
Data Validation
      ↓
Feature Engineering
      ↓
Scaling
      ↓
Isolation Forest Model
      ↓
Anomaly Scores
      ↓
Flagged Transactions
      ↓
Evaluation & Reporting
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python src/train_model.py
```

### 3. Run predictions
```bash
python src/predict.py
```

### 4. Evaluate model performance
```bash
python src/evaluate.py
```

## Features Used
- `trade_amount`
- `settlement_delay_hours`
- `break_count`
- `counterparty_score`
- `trade_type_encoded`
- `region_encoded`

## Example Output
The prediction pipeline creates:
```text
outputs/flagged_trade_anomalies.csv
```

This file contains trade transactions marked as normal or anomalous.

## Results
Model performance is saved in:
```text
outputs/metrics.txt
```

Visual outputs:
```text
outputs/confusion_matrix.png
outputs/roc_curve.png
```

## Future Improvements
- Add real-time streaming with Kafka
- Deploy model with FastAPI
- Add SHAP explainability
- Add MLflow model registry
- Add Airflow-based retraining pipeline
- Add dashboard using Streamlit or Power BI

## Interview Talking Points
This project demonstrates how anomaly detection can reduce manual investigation effort in financial operations. The workflow includes feature engineering, model training, evaluation, and batch scoring. The same pattern can be extended to production by adding orchestration, monitoring, and API deployment.

## License
MIT License
