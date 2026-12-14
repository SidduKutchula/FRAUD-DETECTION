"""Exploratory Data Analysis (EDA) and leak-free preprocessing for Credit Card Fraud."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import (
    DATA_DIR,
    DOCS_DIR,
    FEATURES,
    SCALE_COLS,
    ensure_project_dirs,
    resolve_path,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def inspect_dataset(df: pd.DataFrame) -> dict[str, int | float]:
    """Print dataset shape, info, missing values, duplicates, and class imbalance."""
    print("=== DATASET OVERVIEW ===")
    print(f"Shape: {df.shape}")
    print("\n--- Info ---")
    df.info()

    null_count = int(df.isna().sum().sum())
    dup_count = int(df.duplicated().sum())
    print(f"\nTotal Missing Values: {null_count}")
    print(f"Total Duplicate Rows: {dup_count}")

    counts = df["Class"].value_counts().sort_index()
    legit_count = int(counts.get(0, 0))
    fraud_count = int(counts.get(1, 0))
    total = len(df) or 1
    legit_pct = (legit_count / total) * 100
    fraud_pct = (fraud_count / total) * 100

    print("\n=== CLASS IMBALANCE ===")
    print(f"Legitimate (Class=0): {legit_count:,} ({legit_pct:.2f}%)")
    print(f"Fraud      (Class=1): {fraud_count:,} ({fraud_pct:.2f}%)")

    return {
        "rows": len(df),
        "nulls": null_count,
        "duplicates": dup_count,
        "legit_count": legit_count,
        "fraud_count": fraud_count,
        "legit_pct": legit_pct,
        "fraud_pct": fraud_pct,
    }


def generate_eda_plots(df: pd.DataFrame, docs_dir: Path = DOCS_DIR) -> None:
    """Generate and save class distribution, amount distribution, and correlation heatmap."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    counts = df["Class"].value_counts().sort_index()
    labels = ["Legitimate (0)", "Fraud (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    total = sum(values) or 1

    fig, ax = plt.subplots(figsize=(7, 5.5))
    bars = ax.bar(labels, values, color=["#2ecc71", "#e74c3c"], edgecolor="black", alpha=0.88)
    ax.set_yscale("log")
    ax.set_ylim(top=max(values) * 3.5)
    ax.set_title("Transaction Class Distribution (Log Scale)", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Transaction Count (log scale)")
    for bar, val in zip(bars, values):
        pct = (val / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.15,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(docs_dir / "EDA_class_dist.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(df[df["Class"] == 0]["Amount"], bins=50, ax=axes[0], color="#2ecc71", kde=False)
    axes[0].set_title("Legitimate Transaction Amount Distribution")
    axes[0].set_xlabel("Amount ($)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_yscale("log")

    sns.histplot(df[df["Class"] == 1]["Amount"], bins=40, ax=axes[1], color="#e74c3c", kde=True)
    axes[1].set_title("Fraudulent Transaction Amount Distribution")
    axes[1].set_xlabel("Amount ($)")
    axes[1].set_ylabel("Frequency")

    plt.suptitle("Transaction Amount Distribution by Class", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(docs_dir / "EDA_amount.png", dpi=150)
    plt.close(fig)

    v_cols = [f"V{i}" for i in range(1, 29)]
    corr = df[v_cols].corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.2, ax=ax)
    ax.set_title("Correlation Heatmap of PCA Features (V1 - V28)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(docs_dir / "EDA_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    logger.info("Saved EDA plots to %s", docs_dir)


def run_eda() -> None:
    """Execute full EDA pipeline: load, inspect, clean, plot, and verify leak-free scaling."""
    try:
        ensure_project_dirs()
        csv_path = resolve_path("creditcard.csv", DATA_DIR)
        raw_df = pd.read_csv(csv_path)

        inspect_dataset(raw_df)

        clean_df = raw_df.fillna(0).drop_duplicates().reset_index(drop=True)
        print(f"\nCleaned Shape (after fillna(0) & drop_duplicates): {clean_df.shape}")

        generate_eda_plots(clean_df, DOCS_DIR)

        X = clean_df[FEATURES]
        y = clean_df["Class"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        scaler = StandardScaler()
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        X_train_scaled[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
        X_test_scaled[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])

        print("\n=== LEAK-FREE PREPROCESSING VERIFICATION ===")
        print(f"Train shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}")
        print(f"Train Fraud %: {y_train.mean() * 100:.4f}%, Test Fraud %: {y_test.mean() * 100:.4f}%")
        print(f"Scaler fitted ONLY on Train Time & Amount -> means={scaler.mean_.round(2)}")
    except Exception as exc:
        logger.error("EDA failed: %s", exc)
        raise


if __name__ == "__main__":
    run_eda()
