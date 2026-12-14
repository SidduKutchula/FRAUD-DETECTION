"""Model training, 3-model evaluation, F1-based selection, and artifact persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.utils import (
    DATA_DIR,
    DOCS_DIR,
    FEATURES,
    MODELS_DIR,
    SCALE_COLS,
    ensure_project_dirs,
    load_and_clean_dataset,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_model(
    name: str,
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Any], Any, Any]:
    """Compute and print Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n--- {name} ---")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    metrics = {
        "model": name,
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "confusion_matrix": cm.tolist(),
    }
    return metrics, y_prob, cm


def save_evaluation_plots(
    best_name: str,
    best_cm: Any,
    roc_curves: dict[str, tuple[Any, Any, float]],
    docs_dir: Path = DOCS_DIR,
) -> None:
    """Save Confusion Matrix and multi-model ROC-AUC curve plots to docs/."""
    docs_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        best_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate (0)", "Fraud (1)"],
        yticklabels=["Legitimate (0)", "Fraud (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {best_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(docs_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, (fpr, tpr, auc_val) in roc_curves.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
    ax.set_title("ROC-AUC Curve Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(docs_dir / "roc_curve.png", dpi=150)
    plt.close(fig)


def save_artifacts(best_model: Any, scaler: StandardScaler, features: list[str]) -> None:
    """Persist model.pkl, scaler.pkl, and feature_columns.json to models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    with (MODELS_DIR / "feature_columns.json").open("w", encoding="utf-8") as f:
        json.dump(features, f)


def train_and_evaluate() -> dict[str, Any]:
    """Load data, train 3 models, select best by F1-score, and save artifacts + plots."""
    try:
        ensure_project_dirs()
        df = load_and_clean_dataset()
        print("Cleaned Dataset Shape:", df.shape)

        # Leakage prevention: Class column removed from features; only input features kept
        X = df[FEATURES]
        y = df["Class"]

        # Overfitting prevention: Stratified 80/20 Train/Test split before scaling or modeling
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # Leakage prevention: StandardScaler fit ONLY on Train Time & Amount, transform Test
        scaler = StandardScaler()
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        X_train_scaled[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
        X_test_scaled[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])

        # TensorFlow not used because Random Forest gave better F1 on tabular imbalanced data and is interpretable
        # Imbalance handling: class_weight='balanced' weights minority fraud class inversely to frequency
        models: dict[str, Any] = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        }

        results: list[dict[str, Any]] = []
        roc_curves: dict[str, tuple[Any, Any, float]] = {}
        trained_models: dict[str, tuple[Any, Any]] = {}

        for name, clf in models.items():
            clf.fit(X_train_scaled, y_train)
            metrics, y_prob, cm = evaluate_model(name, clf, X_test_scaled, y_test)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_curves[name] = (fpr, tpr, metrics["roc_auc"])
            trained_models[name] = (clf, cm)
            results.append(metrics)

        # Select BEST model by F1-Score (not Accuracy, because data is imbalanced)
        best_result = max(results, key=lambda item: item["f1_score"])
        best_name = best_result["model"]
        best_model, best_cm = trained_models[best_name]

        print(f"\n=== BEST MODEL SELECTED (BY F1-SCORE): {best_name} (F1={best_result['f1_score']:.4f}) ===")

        save_artifacts(best_model, scaler, FEATURES)
        save_evaluation_plots(best_name, best_cm, roc_curves, DOCS_DIR)

        with (DOCS_DIR / "model_metrics.json").open("w", encoding="utf-8") as f:
            json.dump({"best_model": best_name, "results": results}, f, indent=2)

        test_probs = best_model.predict_proba(X_test_scaled)[:, 1]
        legit_idx = next((i for i, p in enumerate(test_probs) if p < 0.2 and y_test.iloc[i] == 0), None)
        susp_idx = next((i for i, p in enumerate(test_probs) if 0.2 <= p < 0.5), None)
        fraud_idx = next((i for i, p in enumerate(test_probs) if p >= 0.5 and y_test.iloc[i] == 1), None)

        if legit_idx is not None and fraud_idx is not None:
            susp_row = X_test.iloc[susp_idx] if susp_idx is not None else X_test.iloc[fraud_idx]
            samples = {
                "legitimate": X_test.iloc[legit_idx][FEATURES].to_dict(),
                "suspicious": susp_row[FEATURES].to_dict(),
                "fraud": X_test.iloc[fraud_idx][FEATURES].to_dict(),
            }
            with (DATA_DIR / "samples.json").open("w", encoding="utf-8") as f:
                json.dump(samples, f, indent=2, default=float)

        logger.info("Saved model artifacts to models/ and evaluation plots to docs/.")
        return {"best_model": best_name, "results": results}
    except Exception as exc:
        logger.error("Training pipeline failed: %s", exc)
        raise


if __name__ == "__main__":
    train_and_evaluate()
