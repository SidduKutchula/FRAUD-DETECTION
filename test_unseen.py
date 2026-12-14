"""Verification test generating 100 synthetic unseen transactions (50 legit, 50 fraud)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from predict_function import predict_transaction
from src.utils import DATA_DIR, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_unseen_transactions(seed: int = 42) -> tuple[list[dict[str, float]], list[int]]:
    """Generate 50 legitimate and 50 synthetic fraud-pattern transactions (V14=-5, V17=-8)."""
    rng = np.random.default_rng(seed)
    transactions: list[dict[str, float]] = []
    labels: list[int] = []

    for _ in range(50):
        tx = {"Time": float(rng.uniform(0, 172000)), "Amount": float(rng.uniform(1, 300))}
        for i in range(1, 29):
            tx[f"V{i}"] = float(rng.normal(0.0, 0.5))
        transactions.append(tx)
        labels.append(0)

    for _ in range(50):
        tx = {"Time": float(rng.uniform(0, 172000)), "Amount": float(rng.uniform(1, 500))}
        for i in range(1, 29):
            tx[f"V{i}"] = float(rng.normal(0.0, 0.3))
        tx["V14"] = -5.0
        tx["V17"] = -8.0
        tx["V10"] = float(-5.5 + rng.normal(0.0, 0.4))
        tx["V12"] = float(-6.0 + rng.normal(0.0, 0.4))
        tx["V4"] = float(4.5 + rng.normal(0.0, 0.4))
        tx["V11"] = float(3.8 + rng.normal(0.0, 0.3))
        tx["V3"] = float(-6.5 + rng.normal(0.0, 0.5))
        tx["V16"] = float(-4.0 + rng.normal(0.0, 0.3))
        transactions.append(tx)
        labels.append(1)

    return transactions, labels


def run_unseen_test() -> float:
    """Test predict_transaction on 100 synthetic unseen transactions and print accuracy."""
    try:
        transactions, y_true = generate_unseen_transactions()
        y_pred: list[int] = []
        result_counts: dict[str, int] = {}

        for tx in transactions:
            res = predict_transaction(**tx)
            label_str = res["result"]
            result_counts[label_str] = result_counts.get(label_str, 0) + 1
            y_pred.append(1 if res["fraud_probability"] >= 0.5 else 0)

        acc = float(accuracy_score(y_true, y_pred))
        print("=== UNSEEN DATA TEST (100 SYNTHETIC TRANSACTIONS) ===")
        print(f"Predicted label counts: {result_counts}")
        print(f"Accuracy on 100 unseen transactions: {acc * 100:.2f}%")
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=["Legitimate", "Fraud"], zero_division=0))

        # Verify real fraud & legit sample from creditcard.csv
        df = pd.read_csv(resolve_path("creditcard.csv", DATA_DIR))
        f_res = predict_transaction(**df[df["Class"] == 1].iloc[0].drop("Class").to_dict())
        l_res = predict_transaction(**df[df["Class"] == 0].iloc[0].drop("Class").to_dict())
        print("Real Fraud:", f_res, "| Real Legit:", l_res)
        status = "PASS" if f_res["result"] == "Potentially Fraudulent" and l_res["result"] == "Legitimate" else "FAIL - Check threshold"
        print("Real Sample Check:", status)
        return acc
    except Exception as exc:
        logger.error("Unseen test failed: %s", exc)
        raise


if __name__ == "__main__":
    run_unseen_test()
