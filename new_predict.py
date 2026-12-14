"""Batch prediction pipeline for unseen CSV files with schema normalization."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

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


def predict_csv(
    input_csv: Path | str | None = None,
    output_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Load any unseen CSV, align columns, scale Time/Amount, predict, and save to data/."""
    try:
        model, scaler, features = load_artifacts()

        source_path = Path(input_csv) if input_csv is not None else resolve_path("new_data.csv", DATA_DIR)
        df_new = pd.read_csv(source_path)
        logger.info("Loaded unseen CSV '%s' with %d rows and %d columns.", source_path.name, len(df_new), df_new.shape[1])

        if "Class" in df_new.columns:
            df_new = df_new.drop(columns=["Class"])

        df_prepared = prepare_features(df_new, features, scaler)
        probs = model.predict_proba(df_prepared)[:, 1]
        out = pd.DataFrame(
            {
                "Fraud_Probability": probs.round(6),
                "Result": [classify_probability(float(p)) for p in probs],
            }
        )

        target_path = Path(output_csv) if output_csv is not None else (DATA_DIR / "new_predictions.csv")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(target_path, index=False)
        print(f"Saved predictions to {target_path}")
        print(out["Result"].value_counts())
        return out
    except Exception as exc:
        logger.error("Batch prediction failed: %s", exc)
        raise


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    predict_csv(arg)
