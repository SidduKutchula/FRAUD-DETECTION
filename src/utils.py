"""Shared configuration, artifact loading, and preprocessing utilities."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
DOCS_DIR: Path = BASE_DIR / "docs"

FEATURES: list[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
SCALE_COLS: list[str] = ["Time", "Amount"]


def resolve_path(filename: str, preferred_dir: Path) -> Path:
    """Resolve a file from preferred_dir first, falling back to project root."""
    candidate = preferred_dir / filename
    if candidate.exists():
        return candidate
    root_candidate = BASE_DIR / filename
    if root_candidate.exists():
        return root_candidate
    raise FileNotFoundError(
        f"Could not find '{filename}' in '{preferred_dir}' or '{BASE_DIR}'."
    )


def ensure_project_dirs() -> None:
    """Ensure standard project directories exist."""
    for directory in (DATA_DIR, MODELS_DIR, DOCS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_and_clean_dataset(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load creditcard.csv, fill missing values with 0, and drop duplicate rows."""
    target = Path(csv_path) if csv_path is not None else resolve_path("creditcard.csv", DATA_DIR)
    df = pd.read_csv(target)
    return df.fillna(0).drop_duplicates().reset_index(drop=True)


@lru_cache(maxsize=2)
def _load_cached_artifacts(
    model_path: str,
    model_mtime: float,
    scaler_path: str,
    scaler_mtime: float,
    features_path: str,
    features_mtime: float,
) -> tuple[Any, Any, list[str]]:
    """Load and cache artifacts keyed by file paths and modification timestamps."""
    del model_mtime, scaler_mtime, features_mtime
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with Path(features_path).open("r", encoding="utf-8") as f:
        features: list[str] = json.load(f)
    return model, scaler, features


def load_artifacts() -> tuple[Any, Any, list[str]]:
    """Load trained model, scaler, and ordered feature column names from models/."""
    try:
        model_path = resolve_path("model.pkl", MODELS_DIR)
        scaler_path = resolve_path("scaler.pkl", MODELS_DIR)
        features_path = resolve_path("feature_columns.json", MODELS_DIR)
        return _load_cached_artifacts(
            str(model_path),
            model_path.stat().st_mtime,
            str(scaler_path),
            scaler_path.stat().st_mtime,
            str(features_path),
            features_path.stat().st_mtime,
        )
    except Exception as exc:
        logger.error("Failed to load model artifacts: %s", exc)
        raise


def prepare_features(df: pd.DataFrame, features: list[str], scaler: Any) -> pd.DataFrame:
    """Align columns to training order, fill missing values with 0, and scale Time/Amount."""
    processed = df.copy()
    for col in features:
        if col not in processed.columns:
            processed[col] = 0.0
    processed = processed[features].fillna(0.0)
    processed[SCALE_COLS] = scaler.transform(processed[SCALE_COLS])
    return processed


def classify_probability(prob: float) -> str:
    """Map predicted fraud probability to risk category label.

    Uses 0.5 threshold (instead of 0.7) because on heavily imbalanced fraud data
    real fraud cases often score around 0.67 and would otherwise be missed.
    """
    if prob >= 0.5:
        return "Potentially Fraudulent"
    if prob >= 0.2:
        return "Suspicious"
    return "Legitimate"
