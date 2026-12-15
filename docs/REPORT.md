# Project Report: Credit Card Fraud Detection System

---

## Page 1: Introduction

### 1.1 Background & Problem Statement
Digital payment growth has led to a sharp increase in fraudulent card transactions. Detecting credit card fraud in real time is difficult because legitimate transactions vastly outnumber fraudulent ones, and fraud patterns evolve continuously.

### 1.2 Dataset & Source
- **Dataset Source:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`data/creditcard.csv`)
- **Total Raw Rows:** `284,807` transactions across `31` columns
- **Legitimate (`Class = 0`):** `284,315` transactions (**`99.83%`**)
- **Fraudulent (`Class = 1`):** `492` transactions (**`0.17%`**)
- **Features:** `Time` (seconds elapsed), `Amount` (transaction amount), and PCA-transformed `V1`–`V28`
- **Data Quality:** `0` missing values and `1,081` duplicates, yielding **`283,726`** clean rows (`226,980` train / `56,746` test after stratified `80/20` split).
- **Sample Unseen Files Included in Repo:** [data/new_data.csv](../data/new_data.csv) (`100` rows) and [data/samples.json](../data/samples.json) (`legitimate`, `suspicious`, `fraud` payloads).

---

## Page 2: Literature Survey & Design Choices

### 2.1 Rule-Based Systems vs. Machine Learning
Static rule engines (e.g., `if Amount > 10000: Fraud`) create high false positives and miss low-value fraudulent probes. Supervised machine learning learns multi-feature decision boundaries directly from historical behavior (`model.predict_proba()`).

### 2.2 Imbalanced Tabular Classification & Model Choice
With `0.17%` fraud prevalence, predicting "Legitimate" for all records yields `99.83%` accuracy with `0%` fraud detection. Using cost-sensitive tree ensembles (`RandomForestClassifier` with `class_weight="balanced"`) and selecting the winner by **F1-Score** ensures balanced precision and recall. TensorFlow was intentionally not used because Random Forest achieved superior F1 (`0.8214`) on imbalanced tabular data while remaining fast and interpretable.

---

## Page 3: Methodology & Complete System Architecture

### 3.1 Cleaning & Leakage Prevention (`EDA.py`, `train.py`, `src/utils.py`)
1. Fill nulls with `0` (`fillna(0)`) and drop `1,081` duplicates (`drop_duplicates()`).
2. Remove `Class` from `FEATURES` before splitting, scaling, or predicting.
3. Split `80/20` with `stratify=y, random_state=42` (`0.1665%` train fraud vs `0.1674%` test fraud).
4. Fit `StandardScaler` **only** on training `Time` and `Amount`, then transform test and inference rows (`models/scaler.pkl`).

### 3.2 Exploratory Data Analysis
![Class Distribution](EDA_class_dist.png)
![Amount Distribution](EDA_amount.png)
![Correlation Heatmap](EDA_correlation_heatmap.png)

### 3.3 End-to-End Architecture
1. **Offline Training Pipeline:** `data/creditcard.csv` → cleaning & stratified split → `StandardScaler` fit on train `Time`/`Amount` → 3-model comparison → `models/model.pkl`, `models/scaler.pkl`, `models/feature_columns.json` + plots in `docs/`.
2. **Online Real-Time Serving Pipeline:** `User / Swagger UI` → `FastAPI (app.py)` validates `TransactionInput` → `predict_transaction()` (`predict_function.py`) loads `mtime`-cached artifacts (`src/utils.py`) and computes `model.predict_proba()` → `MongoDB Atlas (fraud_db.predictions)`.
3. **Batch Unseen CSV Pipeline:** Any CSV → `new_predict.py` aligns columns (`missing -> 0`, drop extras, scale `Time`/`Amount`) → `data/new_predictions.csv`.

---

## Page 4: Results, Working Demonstration & Validation

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (`max_iter=1000`) | 0.9991 | 0.8485 | 0.5895 | 0.6957 | **0.9563** |
| Decision Tree (`max_depth=10`) | 0.9993 | 0.8919 | 0.6947 | 0.7811 | 0.8753 |
| **Random Forest** (`n_estimators=100, max_depth=20, class_weight="balanced"`) | **0.9995** | **0.9452** | **0.7263** | **0.8214** | 0.9426 |

![Confusion Matrix](confusion_matrix.png)
![ROC-AUC Curve](roc_curve.png)

- **Confusion Matrix (Random Forest):** `TN = 56,647`, `FP = 4`, `FN = 26`, `TP = 69`.
- **Single-Transaction Demo (`predict_function.py`):**
  - `Real Fraud`: `{'fraud_probability': 0.669999, 'result': 'Potentially Fraudulent'}`
  - `Real Legit`: `{'fraud_probability': 0.0, 'result': 'Legitimate'}`
  - `Suspicious`: `{'fraud_probability': 0.299887, 'result': 'Suspicious'}`
- **Synthetic Unseen Validation (`test_unseen.py`):** **`100.00%` accuracy** across `100` unseen transactions (`50` legitimate, `50` fraud pattern) + `Real Sample Check: PASS`.

![Training and Verification Output](result1(b).png)

---

## Page 5: API Documentation & MongoDB Atlas Integration

- `GET /`: Root status with links to `/docs` and `/health`.
- `GET /health`: Returns `{"status": "ok"}`.
- `POST /predict`: Validates `{Time, Amount, V1..V28}`, invokes `predict_transaction()`, classifies probability (`<0.2` Legitimate, `0.2–0.5` Suspicious, `>=0.5` Potentially Fraudulent), and logs to MongoDB Atlas `fraud_db.predictions`.
- `GET /predictions`: Returns the latest `20` entries sorted by `timestamp` descending.
- `GET /stats`: Returns `total`, `fraud_count`, `legit_count`, and `suspicious_count`.
- **Interactive Docs:** Automatically available at `/docs` (Swagger UI) and `/redoc` (ReDoc).
- **Resilience:** Reads `MONGO_URI` via `.env` (`load_dotenv(..., override=True)`, fallback `mongodb://localhost:27017/`), configures `certifi` TLS for `mongodb+srv://`, reuses one `MongoClient` with clean `lifespan` shutdown, and never crashes if Atlas is unreachable.

![API Predictions Output](predictions.png)

---

## Page 6: Conclusion, Submission Checklist & Future Work

### 6.1 Submission Checklist
- **Complete Python Source Code:** `src/utils.py`, `EDA.py`, `train.py`, `predict_function.py`, `app.py`, `new_predict.py`, `test_unseen.py`, `analysis.ipynb`
- **Dataset & Source:** Kaggle Credit Card Fraud Detection (`data/creditcard.csv`, `data/new_data.csv`, `data/samples.json`)
- **Trained Model:** `models/model.pkl`, `models/scaler.pkl`, `models/feature_columns.json` (Git LFS)
- **GitHub Repository:** `https://github.com/SidduKutchula/FRAUD-DETECTION`
- **API Docs, Report & Demo:** FastAPI `/docs`, `README.md`, `docs/REPORT.md`, and verified screenshots/scripts

### 6.2 Future Work
1. Cost-sensitive probability threshold calibration based on chargeback vs. false-alarm costs.
2. Real-time streaming ingestion via Apache Kafka.
3. Feature drift monitoring and scheduled retraining.
