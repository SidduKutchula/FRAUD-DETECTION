# Credit Card Fraud Detection System

An organized, production-ready Machine Learning and FastAPI system for detecting fraudulent credit card transactions on the heavily imbalanced Kaggle Credit Card Fraud dataset (284,807 transactions; 492 fraud cases = 0.17%).

## Project Overview

- **Dataset:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`data/creditcard.csv`)
- **Imbalance Handling:** Stratified 80/20 split (`random_state=42`) and `class_weight="balanced"` in Random Forest
- **Leakage Prevention:** `Class` removed from features; `StandardScaler` fit strictly on training `Time` and `Amount`
- **Model Selection:** Compares Logistic Regression, Decision Tree, and Random Forest using **F1-Score** (selected Random Forest: **0.8214 F1**)
- **Decision Thresholds:** `>= 0.5` = `Potentially Fraudulent`, `0.2–0.5` = `Suspicious`, `< 0.2` = `Legitimate` (calibrated for imbalanced fraud data so real fraud scoring ~0.67 is not missed)
- **Serving & Storage:** FastAPI REST API (`app.py`) with Swagger UI (`/docs`) and MongoDB logging (`predictions`) with graceful fallback

## Architecture Diagram

```text
User -> FastAPI (app.py) -> Random Forest (models/model.pkl) -> MongoDB (predictions)
```

## Directory Structure

```text
FRAUD-DETECTION/
├── data/
│   ├── creditcard.csv              # Kaggle dataset (gitignored)
│   ├── new_data.csv                # Sample unseen batch CSV
│   ├── new_predictions.csv         # Batch inference output
│   └── samples.json                # Legitimate, Suspicious, Fraud examples
├── docs/
│   ├── EDA_class_dist.png          # Class imbalance chart
│   ├── EDA_amount.png              # Transaction amount distributions
│   ├── EDA_correlation_heatmap.png # V1-V28 correlation heatmap
│   ├── confusion_matrix.png        # Random Forest confusion matrix
│   ├── roc_curve.png               # 3-model ROC-AUC curve comparison
│   ├── model_metrics.json          # Saved evaluation metrics
│   ├── output.png                  # Sample terminal run screenshot
│   └── REPORT.md                   # 6-page project report
├── models/
│   ├── model.pkl                   # Best trained model (Git LFS)
│   ├── scaler.pkl                  # Fitted StandardScaler
│   └── feature_columns.json        # Ordered feature schema
├── src/
│   ├── __init__.py
│   └── utils.py                    # Shared paths, artifact loading, and preprocessing
├── analysis.ipynb                  # EDA Jupyter Notebook
├── EDA.py                          # Exploratory Data Analysis pipeline
├── train.py                        # Model training, comparison, and export
├── predict_function.py             # predict_transaction() inference API
├── app.py                          # FastAPI + MongoDB application
├── new_predict.py                  # Unseen batch CSV scoring
├── test_unseen.py                  # 100 synthetic unseen transaction test
├── requirements.txt                # Pinned Python packages
├── .gitattributes                  # Git LFS tracking for *.pkl
└── .gitignore                      # Ignores creditcard.csv, .venv, __pycache__
```

## How to Run

Activate the virtual environment first (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python EDA.py
python train.py
python predict_function.py
python new_predict.py
python test_unseen.py
python -m uvicorn app:app --reload
```

Open interactive Swagger docs at `http://127.0.0.1:8000/docs`.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/predict` | Accepts `{Time, Amount, V1..V28}`, returns probability & result, logs to MongoDB |
| `GET` | `/predictions` | Returns the last 20 predictions stored in MongoDB |
| `GET` | `/stats` | Returns `total`, `fraud_count`, `legit_count`, `suspicious_count` |
| `GET` | `/docs` | Interactive Swagger UI |

## Model Comparison Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9991 | 0.8485 | 0.5895 | 0.6957 | **0.9563** |
| Decision Tree (`max_depth=10`) | 0.9993 | 0.8919 | 0.6947 | 0.7811 | 0.8753 |
| **Random Forest** (`n_estimators=100, max_depth=20, class_weight="balanced"`) | **0.9995** | **0.9452** | **0.7263** | **0.8214** | 0.9426 |
