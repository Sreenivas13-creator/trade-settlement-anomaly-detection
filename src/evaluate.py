"""
evaluate.py

Evaluates the trained Isolation Forest model on the held-out test split:
precision, recall, F1, ROC-AUC, and a confusion matrix. Saves metrics.txt,
confusion_matrix.png, and roc_curve.png to outputs/.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_and_prepare
from simple_ml import (
    confusion_matrix,
    f1_score,
    load,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from utils import MODEL_PATH, OUTPUT_DIR


def scores_to_anomaly_probability(model, X):
    """Convert IsolationForest's decision_function (higher = more normal)
    into an anomaly "probability"-like score in [0, 1] (higher = more anomalous)
    for ROC-AUC computation."""
    raw_scores = model.decision_function(X)  # higher = more normal
    anomaly_score = -raw_scores
    # min-max normalize to [0, 1]
    min_s, max_s = anomaly_score.min(), anomaly_score.max()
    if max_s > min_s:
        return (anomaly_score - min_s) / (max_s - min_s)
    return np.zeros_like(anomaly_score)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, X, scaler = load_and_prepare()

    split = load(os.path.join(OUTPUT_DIR, "train_test_split.joblib"))
    test_idx = split["test_idx"]

    model = load(MODEL_PATH)

    X_test = X[test_idx]
    y_true = df["is_anomaly"].values[test_idx]

    raw_pred = model.predict(X_test)  # 1 = normal, -1 = anomaly
    y_pred = (raw_pred == -1).astype(int)
    y_score = scores_to_anomaly_probability(model, X_test)

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_score)
    cm = confusion_matrix(y_true, y_pred)

    print("=== Trade Settlement Anomaly Detection - Evaluation ===")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print("Confusion Matrix:")
    print(cm)

    metrics_path = os.path.join(OUTPUT_DIR, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("Trade Settlement Anomaly Detection - Model Metrics\n")
        f.write("====================================================\n")
        f.write(f"Test set size: {len(y_true)}\n")
        f.write(f"True anomaly rate in test set: {y_true.mean():.2%}\n\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n")
        f.write(f"ROC-AUC: {roc_auc:.4f}\n\n")
        f.write("Confusion Matrix (rows=true, cols=predicted; 0=normal, 1=anomaly):\n")
        f.write(np.array2string(cm))
        f.write("\n")
    print(f"Saved metrics to {metrics_path}")

    fig_cm, ax_cm = plt.subplots(figsize=(5, 5))
    labels = ["Normal", "Anomaly"]
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(labels)
    ax_cm.set_yticklabels(labels)
    ax_cm.set_xlabel("Predicted label")
    ax_cm.set_ylabel("True label")
    ax_cm.set_title("Confusion Matrix - Trade Settlement Anomalies")
    for i in range(2):
        for j in range(2):
            text_color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", color=text_color, fontsize=14)
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=120)
    plt.close(fig_cm)
    print(f"Saved confusion matrix plot to {cm_path}")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    ax_roc.plot(fpr, tpr, label=f"Isolation Forest (AUC = {roc_auc:.3f})", color="darkorange")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve - Trade Settlement Anomaly Detection")
    ax_roc.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(OUTPUT_DIR, "roc_curve.png")
    plt.savefig(roc_path, dpi=120)
    plt.close(fig_roc)
    print(f"Saved ROC curve plot to {roc_path}")


if __name__ == "__main__":
    main()
