"""Single-transaction fraud prediction module using trained ML artifacts."""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from src.utils import (
    DATA_DIR,
    classify_probability,
    load_artifacts,
    prepare_features,
    resolve_path,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def predict_transaction(
    Time: float,
    Amount: float,
    V1: float = 0.0,
    V2: float = 0.0,
    V3: float = 0.0,
    V4: float = 0.0,
    V5: float = 0.0,
    V6: float = 0.0,
    V7: float = 0.0,
    V8: float = 0.0,
    V9: float = 0.0,
    V10: float = 0.0,
    V11: float = 0.0,
    V12: float = 0.0,
    V13: float = 0.0,
    V14: float = 0.0,
    V15: float = 0.0,
    V16: float = 0.0,
    V17: float = 0.0,
    V18: float = 0.0,
    V19: float = 0.0,
    V20: float = 0.0,
    V21: float = 0.0,
    V22: float = 0.0,
    V23: float = 0.0,
    V24: float = 0.0,
    V25: float = 0.0,
    V26: float = 0.0,
    V27: float = 0.0,
    V28: float = 0.0,
) -> dict[str, Any]:
    """Predict fraud probability and label for one transaction using model.predict_proba()."""
    try:
        model, scaler, features = load_artifacts()

        row: dict[str, float] = {
            "Time": float(Time),
            "Amount": float(Amount),
            "V1": float(V1), "V2": float(V2), "V3": float(V3), "V4": float(V4),
            "V5": float(V5), "V6": float(V6), "V7": float(V7), "V8": float(V8),
            "V9": float(V9), "V10": float(V10), "V11": float(V11), "V12": float(V12),
            "V13": float(V13), "V14": float(V14), "V15": float(V15), "V16": float(V16),
            "V17": float(V17), "V18": float(V18), "V19": float(V19), "V20": float(V20),
            "V21": float(V21), "V22": float(V22), "V23": float(V23), "V24": float(V24),
            "V25": float(V25), "V26": float(V26), "V27": float(V27), "V28": float(V28),
        }

        df = pd.DataFrame([row])
        df_prepared = prepare_features(df, features, scaler)

        fraud_prob = float(model.predict_proba(df_prepared)[0][1])
        return {
            "fraud_probability": round(fraud_prob, 6),
            "result": classify_probability(fraud_prob),
        }
    except Exception as exc:
        logger.error("Prediction failed: %s", exc)
        raise


def run_demo() -> None:
    """Run real creditcard.csv fraud/legit predictions plus suspicious sample test."""
    try:
        csv_path = resolve_path("creditcard.csv", DATA_DIR)
        df = pd.read_csv(csv_path)
        fraud_row = df[df["Class"] == 1].iloc[0].drop("Class").to_dict()
        legit_row = df[df["Class"] == 0].iloc[0].drop("Class").to_dict()
        print("Real Fraud:", predict_transaction(**fraud_row))
        print("Real Legit:", predict_transaction(**legit_row))
    except FileNotFoundError:
        samples_path = resolve_path("samples.json", DATA_DIR)
        with samples_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        print("Real Fraud:", predict_transaction(**loaded["fraud"]))
        print("Real Legit:", predict_transaction(**loaded["legitimate"]))

    samples_file = DATA_DIR / "samples.json"
    if samples_file.exists():
        with samples_file.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        if "suspicious" in loaded:
            print("Suspicious:", predict_transaction(**loaded["suspicious"]))


if __name__ == "__main__":
    run_demo()
