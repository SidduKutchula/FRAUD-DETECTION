# Project Report: Credit Card Fraud Detection System

---

## Page 1: Introduction

### 1.1 Background & Problem Statement
Digital payment growth has led to a sharp increase in fraudulent card transactions. Detecting credit card fraud in real time is difficult because legitimate transactions vastly outnumber fraudulent ones, and fraud patterns evolve continuously.

### 1.2 Dataset Characteristics
This project uses the [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (`data/creditcard.csv`):
- **Total Raw Rows:** 284,807 transactions across 31 columns
- **Legitimate (`Class = 0`):** 284,315 transactions (**99.83%**)
- **Fraudulent (`Class = 1`):** 492 transactions (**0.17%**)
- **Features:** `Time`, `Amount`, and PCA-transformed `V1`–`V28`
- **Data Quality:** `0` missing values and `1,081` duplicates, yielding **283,726** clean rows (`226,980` train / `56,746` test after stratified 80/20 split).

---

## Page 2: Literature Survey

### 2.1 Rule-Based Systems vs. Machine Learning
Static rule engines (e.g., flagging transactions over a fixed amount) create high false positives and miss low-value fraudulent probes. Supervised machine learning learns multi-feature decision boundaries directly from historical behavior.

### 2.2 Imbalanced Tabular Classification & Model Choice
With 0.17% fraud prevalence, predicting "Legitimate" for all records yields 99.83% accuracy with 0% fraud detection. Using cost-sensitive tree ensembles (`RandomForestClassifier` with `class_weight="balanced"`) and evaluating via **F1-Score** ensures balanced precision and recall. TensorFlow was intentionally not used because Random Forest achieved higher F1 (`0.8214`) on imbalanced tabular features while staying interpretable.

---

## Page 3: Methodology & Architecture

### 3.1 Cleaning & Leakage Prevention
1. Fill nulls with `0` and drop `1,081` duplicates.
2. Separate `Class` from `FEATURES` before splitting or scaling.
3. Split 80/20 with `stratify=y, random_state=42`.
4. Fit `StandardScaler` **only** on training `Time` and `Amount`, then transform test and inference rows.

### 3.2 Exploratory Data Analysis
![Class Distribution](EDA_class_dist.png)
![Amount Distribution](EDA_amount.png)
![Correlation Heatmap](EDA_correlation_heatmap.png)

### 3.3 System Architecture
`User -> FastAPI (app.py) -> Random Forest (models/model.pkl) -> MongoDB (predictions)`

---

## Page 4: Results & Evaluation

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (`max_iter=1000`) | 0.9991 | 0.8485 | 0.5895 | 0.6957 | 0.9563 |
| Decision Tree (`max_depth=10`) | 0.9993 | 0.8919 | 0.6947 | 0.7811 | 0.8753 |
| **Random Forest** (`n_estimators=100, max_depth=20, class_weight="balanced"`) | **0.9995** | **0.9452** | **0.7263** | **0.8214** | 0.9426 |

![Confusion Matrix](confusion_matrix.png)
![ROC-AUC Curve](roc_curve.png)

- **Confusion Matrix (Random Forest):** `TN = 56,647`, `FP = 4`, `FN = 26`, `TP = 69`.
- **Synthetic Unseen Validation (`test_unseen.py`):** **100.00% accuracy** across 100 unseen transactions (50 legitimate, 50 fraud pattern).

---

## Page 5: API & MongoDB Integration

- `POST /predict`: Validates `{Time, Amount, V1..V28}`, invokes `predict_transaction()`, classifies probability (`<0.2` Legitimate, `0.2–0.5` Suspicious, `>=0.5` Potentially Fraudulent), and logs to MongoDB `predictions`.
- `GET /predictions`: Returns the latest 20 entries sorted by `timestamp` descending.
- `GET /stats`: Returns `total`, `fraud_count`, `legit_count`, and `suspicious_count`.
- `GET /health`: Returns `{"status": "ok"}`.
- **Resilience:** Reads `MONGO_URI` (fallback `mongodb://localhost:27017/`). If MongoDB is unreachable, logs a warning and returns predictions without crashing.

---

## Page 6: Conclusion & Future Work

### 6.1 Conclusion
The project delivers a clean, modular Fraud Detection pipeline (`src/`, `models/`, `data/`, `docs/`) backed by leak-free preprocessing, F1-driven model selection (`0.8214`), unseen CSV scoring, and a fault-tolerant FastAPI + MongoDB API.

### 6.2 Future Work
1. Cost-sensitive probability threshold calibration.
2. Real-time streaming ingestion via Kafka.
3. Feature drift monitoring and scheduled retraining.
