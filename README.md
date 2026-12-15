# Credit Card Fraud Detection System — Detailed Project Report & Documentation

An end-to-end Machine Learning and FastAPI system for real-time and batch credit card fraud detection on the heavily imbalanced [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (`284,807` transactions; `492` fraud cases = `0.17%`).

> **Quick Highlights:** Random Forest selected by **F1-Score (`0.8214`)** over Logistic Regression (`0.6957`) and Decision Tree (`0.7811`) • **99.95% Accuracy** & **94.52% Precision** on `56,746` stratified test rows • **100.00% Accuracy** on `100` synthetic unseen transactions • FastAPI REST service with automatic Swagger UI (`/docs`) and **MongoDB Atlas** logging with non-crashing fallback.

---

## 1. Executive Summary & Problem Statement

Credit card fraud detection poses two core engineering challenges:
1. **Extreme Class Imbalance (`99.83%` Legitimate vs. `0.17%` Fraud):** A naive model that predicts "Legitimate" for every transaction achieves `99.83%` accuracy while catching `0%` of fraudulent activity. Therefore, **F1-Score**, **Precision**, **Recall**, and **ROC-AUC** must guide model selection instead of raw accuracy.
2. **Production Readiness & Data Leakage Prevention:** Real-world fraud APIs must never rely on brittle hardcoded amount thresholds, must prevent train/test preprocessing leakage, must handle schema mismatches on unseen batch CSVs, and must remain online even if the database becomes temporarily unreachable.

This project solves all of these requirements in a clean, modular Python codebase (`src/`, `models/`, `data/`, `docs/`) backed by FastAPI and MongoDB Atlas.

---

## 2. System Architecture

```text
+---------------+       JSON Payload        +----------------------+       Aligned Features       +------------------------+
|  User / App   | ------------------------> |    FastAPI Backend   | -------------------------->  |  Random Forest Model   |
| (Swagger/API) | <------------------------ |       (app.py)       | <--------------------------  |   (models/model.pkl)   |
+---------------+   Prob + Label + Status   +----------------------+     model.predict_proba()    +------------------------+
                                                       |
                                                       | Insert / Query (try-except fallback)
                                                       v
                                              +----------------------+
                                              |    MongoDB Atlas     |
                                              | fraud_db.predictions |
                                              +----------------------+
```

**Flow:** `User -> FastAPI (app.py) -> Random Forest (models/model.pkl + models/scaler.pkl) -> MongoDB Atlas (fraud_db.predictions)`

---

## 3. Dataset Overview & Exploratory Data Analysis (EDA)

- **Source:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`data/creditcard.csv`, excluded from Git via `.gitignore` due to `150.8 MB` size)
- **Raw Dimensions:** `284,807` rows × `31` columns (`Time`, `V1`–`V28` PCA features, `Amount`, `Class`)
- **Missing Values:** `0` nulls (defensive `.fillna(0)` applied in preprocessing)
- **Duplicates Removed:** `1,081` duplicate rows dropped → **`283,726` clean rows**
- **Class Imbalance:**
  - **Legitimate (`Class = 0`):** `284,315` (`99.83%`)
  - **Fraudulent (`Class = 1`):** `492` (`0.17%`)

### EDA Visualizations

| Class Distribution (Log Scale) | Transaction Amount by Class |
| :---: | :---: |
| ![Class Distribution](docs/EDA_class_dist.png) | ![Amount Distribution](docs/EDA_amount.png) |

![PCA Feature Correlation Heatmap](docs/EDA_correlation_heatmap.png)

*Insight:* Because `V1`–`V28` are orthogonal PCA components, pairwise correlations between them are near zero, while fraudulent transactions cluster around lower amounts and specific negative PCA shifts (such as `V14`, `V17`, `V10`, `V12`).

---

## 4. Methodology, Imbalance Handling & Leakage Prevention

All preprocessing and modeling safeguards are enforced in [train.py](train.py) and [src/utils.py](src/utils.py):

| Engineering Challenge | Implemented Solution |
| :--- | :--- |
| **Target Leakage** | `Class` is stripped from `FEATURES` before splitting, scaling, or scoring (`prepare_features()` drops extra columns including `Class`). |
| **Scaling Leakage** | `StandardScaler` is fitted **only** on training `Time` and `Amount` (`X_train`), then applied via `.transform()` to `X_test` and inference inputs (`V1`–`V28` remain untouched). |
| **Overfitting & Stratification** | Stratified `80/20` train/test split (`stratify=y, random_state=42`) yields `226,980` train rows (`0.1665%` fraud) and `56,746` test rows (`0.1674%` fraud). |
| **Class Imbalance** | Random Forest uses `class_weight="balanced"` to weight minority fraud errors inversely proportional to class frequency. |
| **Why Not TensorFlow** | Tree ensembles outperform neural networks on tabular imbalanced data with mixed feature scales while staying fast and interpretable via feature importances. |
| **Calibrated Probability Thresholds** | Predictions come strictly from `model.predict_proba(df)[0][1]` (zero hardcoded amount rules): **`>= 0.5`** → `Potentially Fraudulent`, **`0.2–0.5`** → `Suspicious`, **`< 0.2`** → `Legitimate` (prevents missing real fraud scoring `~0.67`). |

---

## 5. Model Comparison & Evaluation Results

All three models were trained and evaluated on the exact same stratified `80/20` split (`56,746` test transactions):

| Model | Hyperparameters | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `max_iter=1000, random_state=42` | 0.9991 | 0.8485 | 0.5895 | 0.6957 | **0.9563** |
| Decision Tree | `max_depth=10, random_state=42` | 0.9993 | 0.8919 | 0.6947 | 0.7811 | 0.8753 |
| **Random Forest (Selected)** | `n_estimators=100, max_depth=20, class_weight="balanced"` | **0.9995** | **0.9452** | **0.7263** | **0.8214** | 0.9426 |

### Best Model Confusion Matrix & ROC-AUC Comparison

- **Confusion Matrix (`Random Forest`):**
  - True Negatives (`Legitimate → Legitimate`): **`56,647`**
  - False Positives (`Legitimate → Fraud`): **`4`**
  - False Negatives (`Fraud → Legitimate`): **`26`**
  - True Positives (`Fraud → Fraud`): **`69`**

| Confusion Matrix — Random Forest | 3-Model ROC-AUC Comparison |
| :---: | :---: |
| ![Confusion Matrix](docs/confusion_matrix.png) | ![ROC Curve](docs/roc_curve.png) |

### Verification on Real & Unseen Data

- **Single Transaction Inference (`predict_function.py`):**
  - `Real Fraud` (`creditcard.csv` fraud row 0): `{'fraud_probability': 0.669999, 'result': 'Potentially Fraudulent'}`
  - `Real Legit` (`creditcard.csv` legit row 0): `{'fraud_probability': 0.0, 'result': 'Legitimate'}`
  - `Suspicious` (sample test row): `{'fraud_probability': 0.299887, 'result': 'Suspicious'}`
- **Unseen Synthetic Stress Test (`test_unseen.py`):** Evaluated `100` newly generated unseen transactions (`50` normal + `50` fraud-pattern with `V14=-5.0, V17=-8.0` and companion PCA shifts) → **`100.00%` accuracy** (`50` Legitimate, `50` Potentially Fraudulent) and **`Real Sample Check: PASS`**.
- **Batch CSV Scoring (`new_predict.py`):** Automatically fills missing columns with `0`, drops extra columns, scales `Time` and `Amount`, and writes `Fraud_Probability` + `Result` to [data/new_predictions.csv](data/new_predictions.csv).

| EDA & Preprocessing Output | Training, Model Comparison & Unseen Tests |
| :---: | :---: |
| ![EDA Output](docs/result1(a).png) | ![Training and Test Output](docs/result1(b).png) |

---

## 6. FastAPI REST API & MongoDB Atlas Integration

The REST API in [app.py](app.py) validates inputs with Pydantic (`TransactionInput`), delegates scoring to `predict_transaction()`, and persists timestamped predictions to **MongoDB Atlas** (`fraud_db.predictions`).

### API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Root status and links to `/docs` and `/health` |
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/predict` | Accepts `{Time, Amount, V1..V28}`, predicts via `model.predict_proba()`, logs to MongoDB Atlas |
| `GET` | `/predictions` | Returns the latest `20` predictions sorted by `timestamp` descending |
| `GET` | `/stats` | Returns `total`, `fraud_count`, `legit_count`, and `suspicious_count` from MongoDB |
| `GET` | `/docs` | Interactive Swagger UI documentation |

### MongoDB Atlas Resilience & Browser Inspection

- Uses `python-dotenv` (`load_dotenv(..., override=True)`) to read `MONGO_URI` and `MONGO_DB` from `.env` (falling back to `mongodb://localhost:27017/` if `.env` is absent), with `certifi` TLS support for `mongodb+srv://` Atlas clusters.
- Reuses a single `MongoClient` and closes it cleanly on shutdown via FastAPI `lifespan` (preventing `atexit` thread errors on `Ctrl+C`).
- Wraps all database pings, inserts, and queries in `try-except` so API predictions still return cleanly (`saved_to_database: false` + warning) if Atlas is unreachable or an IP is not yet whitelisted.
- **View Saved Records in MongoDB Atlas (No Compass Needed):** Open **MongoDB Atlas → Clusters → Browse Collections → `fraud_db` → `predictions`** (and ensure your current IP or `0.0.0.0/0` is allowed under **Security → Network Access**).

![API /predictions Response](docs/predictions.png)

---

## 7. Repository Structure

```text
FRAUD-DETECTION/
├── data/
│   ├── creditcard.csv              # Kaggle dataset (gitignored; 150.8 MB)
│   ├── new_data.csv                # Sample unseen batch CSV (100 rows)
│   ├── new_predictions.csv         # Batch inference output (gitignored)
│   └── samples.json                # Sample Legitimate, Suspicious, Fraud payloads
├── docs/
│   ├── EDA_class_dist.png          # Class imbalance chart
│   ├── EDA_amount.png              # Transaction amount distributions
│   ├── EDA_correlation_heatmap.png # V1-V28 correlation heatmap
│   ├── confusion_matrix.png        # Random Forest confusion matrix
│   ├── roc_curve.png               # 3-model ROC-AUC curve comparison
│   ├── model_metrics.json          # Saved evaluation metrics JSON
│   ├── output.png                  # Terminal run screenshot
│   ├── predictions.png             # Live /predictions JSON screenshot
│   ├── result1(a).png              # EDA verification terminal screenshot
│   ├── result1(b).png              # Training & unseen test terminal screenshot
│   └── REPORT.md                   # 6-page condensed report
├── models/
│   ├── model.pkl                   # Best trained Random Forest model (Git LFS)
│   ├── scaler.pkl                  # Fitted StandardScaler for Time & Amount (Git LFS)
│   └── feature_columns.json        # Ordered feature schema (30 features)
├── src/
│   ├── __init__.py
│   └── utils.py                    # Shared paths, mtime-cached artifact loader, preprocessing
├── analysis.ipynb                  # Interactive EDA Jupyter Notebook
├── EDA.py                          # Exploratory Data Analysis pipeline
├── train.py                        # 3-model training, evaluation, and artifact export
├── predict_function.py             # Single-transaction inference API
├── app.py                          # FastAPI + MongoDB Atlas server
├── new_predict.py                  # Unseen batch CSV scoring
├── test_unseen.py                  # 100-row synthetic + real sample verification
├── requirements.txt                # Pinned Python dependencies
├── .env.example                    # Environment variable template for MongoDB Atlas
├── .gitattributes                  # Git LFS tracking for *.pkl
└── .gitignore                      # Ignores .env, creditcard.csv, .venv, __pycache__
```

---

## 8. Installation & How to Run

1. **Clone repository & pull LFS artifacts:**
   ```bash
   git clone https://github.com/SidduKutchula/FRAUD-DETECTION.git
   cd FRAUD-DETECTION
   git lfs install
   git lfs pull
   ```
2. **Activate `.venv` and install dependencies (Windows PowerShell):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Add dataset & MongoDB Atlas credentials:**
   - Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv`.
   - Copy `.env.example` to `.env` and fill in your MongoDB Atlas `MONGO_URI`.
4. **Run the pipeline & API:**
   ```powershell
   python EDA.py
   python train.py
   python predict_function.py
   python new_predict.py
   python test_unseen.py
   python -m uvicorn app:app --reload
   ```
   Open Swagger UI at `http://127.0.0.1:8000/docs`.

---

## 9. Conclusion & Future Work

- **Conclusion:** This project delivers a leak-free, imbalanced-aware Credit Card Fraud Detection system using Random Forest (`F1 = 0.8214`), modular Python utilities, robust batch CSV scoring, and a fault-tolerant FastAPI + MongoDB Atlas backend.
- **Future Improvements:**
  1. Dynamic cost-sensitive probability threshold tuning based on false-positive vs. fraud chargeback costs.
  2. Real-time transaction event streaming with Apache Kafka.
  3. Gradient boosting benchmarks (LightGBM / XGBoost) and automated feature-drift retraining pipelines.

For a condensed 6-page academic report format, see [docs/REPORT.md](docs/REPORT.md).
