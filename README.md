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

## 2. Complete System Architecture

The system follows a two-stage **Offline ML Training + Online Real-Time Inference** architecture:

```text
====================================================================================================
1. OFFLINE TRAINING & VALIDATION PIPELINE (EDA.py + train.py + test_unseen.py)
====================================================================================================
  data/creditcard.csv (284,807 rows, 0.17% Fraud)
         │
         ▼  [EDA.py & src/utils.py: fillna(0), drop_duplicates() -> 283,726 rows]
  Stratified 80/20 Split (train: 226,980 | test: 56,746, random_state=42)
         │
         ├─► Fit StandardScaler ONLY on Train (Time, Amount) ──► models/scaler.pkl
         ├─► Train LogisticRegression, DecisionTree, RandomForest (class_weight="balanced")
         └─► Select Best by F1-Score (Random Forest = 0.8214) ─► models/model.pkl + feature_columns.json
                                                               └─► docs/ (EDA + Confusion Matrix + ROC plots)

====================================================================================================
2. ONLINE REAL-TIME API & STORAGE PIPELINE (app.py + predict_function.py + MongoDB Atlas)
====================================================================================================
+---------------+       JSON Payload        +----------------------+       Aligned Features       +------------------------+
|  User / App   | ------------------------> |    FastAPI Backend   | -------------------------->  |  Random Forest Model   |
| (Swagger/API) | <------------------------ |       (app.py)       | <--------------------------  |   (models/model.pkl)   |
+---------------+   Prob + Label + Status   +----------------------+     model.predict_proba()    +------------------------+
                                                       │
                                                       │ Insert / Query (try-except fallback)
                                                       ▼
                                              +----------------------+
                                              |    MongoDB Atlas     |
                                              | fraud_db.predictions |
                                              +----------------------+

====================================================================================================
3. BATCH CSV INFERENCE PIPELINE (new_predict.py)
====================================================================================================
  Any Unseen CSV ─► prepare_features() (missing->0, drop extras, scale Time/Amount) ─► data/new_predictions.csv
```

### Architecture Component Responsibilities

1. **Shared Core (`src/utils.py`):** Centralizes project directories, dataset cleaning, `mtime`-cached artifact loading (`@lru_cache`), schema alignment (`prepare_features()`), and probability classification (`classify_probability()`).
2. **Training & Evaluation (`EDA.py`, `train.py`):** Prevents target leakage (`Class` dropped) and scaling leakage (`StandardScaler` fit strictly on `X_train`), compares 3 classifiers on identical splits, exports the best model to `models/`, and writes visual evidence to `docs/`.
3. **Inference Engine (`predict_function.py`, `new_predict.py`):** Scores both single transactions (`predict_transaction()`) and arbitrary unseen CSVs strictly via `model.predict_proba()` (`>= 0.5` Fraud, `0.2–0.5` Suspicious, `< 0.2` Legitimate).
4. **API & Persistence Layer (`app.py` + MongoDB Atlas):** Validates transaction JSON with Pydantic (`TransactionInput`), persists timestamped logs to `fraud_db.predictions` via a reusable `MongoClient` with TLS (`certifi`), closes cleanly via FastAPI `lifespan`, and degrades gracefully with a warning if MongoDB is unreachable.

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
| `GET` | `/redoc` | Alternative ReDoc API specification |

### Sample API Request & Response

**Request (`POST /predict`):**
```json
{
  "Time": 406.0,
  "Amount": 0.0,
  "V1": -2.312227, "V2": 1.951992, "V3": -1.609851, "V4": 3.997906,
  "V5": -0.522188, "V6": -1.426545, "V7": -2.537387, "V8": 1.391657,
  "V9": -2.770089, "V10": -2.772272, "V11": 3.202033, "V12": -2.899907,
  "V13": -0.595222, "V14": -4.289254, "V15": 0.389724, "V16": -1.140747,
  "V17": -2.830056, "V18": -0.016822, "V19": 0.416956, "V20": 0.126911,
  "V21": 0.517232, "V22": -0.035049, "V23": -0.465211, "V24": 0.320198,
  "V25": 0.044519, "V26": 0.177840, "V27": 0.261145, "V28": -0.143276
}
```

**Success Response (`200 OK`, saved to MongoDB Atlas):**
```json
{
  "fraud_probability": 0.669999,
  "result": "Potentially Fraudulent",
  "saved_to_database": true,
  "timestamp": "2026-12-14T08:36:30.932465+00:00"
}
```

**Response (`GET /stats`):**
```json
{
  "total": 8,
  "fraud_count": 2,
  "legit_count": 6,
  "suspicious_count": 0
}
```

**Fallback Response (if MongoDB Atlas is unreachable):**
```json
{
  "fraud_probability": 0.669999,
  "result": "Potentially Fraudulent",
  "saved_to_database": false,
  "timestamp": "2026-12-14T08:06:38.384385+00:00",
  "warning": "MongoDB unavailable; prediction not saved."
}
```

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
4. **Run the complete working demonstration:**
   ```powershell
   python EDA.py
   python train.py
   python predict_function.py
   python new_predict.py
   python test_unseen.py
   python -m uvicorn app:app --reload
   ```
5. **Test live API endpoints in a second PowerShell window:**
   - Open Swagger UI in browser: `http://127.0.0.1:8000/docs`
   - Or send a real fraud row from `data/creditcard.csv`:
     ```powershell
     .\.venv\Scripts\python.exe -c "import pandas as pd, requests; df=pd.read_csv('data/creditcard.csv'); row=df[df['Class']==1].iloc[0].drop('Class').to_dict(); print(requests.post('http://127.0.0.1:8000/predict', json=row).json())"
     ```
   - View statistics & recent history: `http://127.0.0.1:8000/stats` and `http://127.0.0.1:8000/predictions`

---

## 9. Submission Checklist Mapping

| Requirement | Delivered Artifact / Location |
| :--- | :--- |
| **Complete Python source code** | [src/utils.py](src/utils.py), [EDA.py](EDA.py), [train.py](train.py), [predict_function.py](predict_function.py), [app.py](app.py), [new_predict.py](new_predict.py), [test_unseen.py](test_unseen.py), [analysis.ipynb](analysis.ipynb) |
| **Dataset & dataset source** | [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`data/creditcard.csv`), plus [data/new_data.csv](data/new_data.csv) and [data/samples.json](data/samples.json) |
| **Trained ML model** | `models/model.pkl`, `models/scaler.pkl`, [models/feature_columns.json](models/feature_columns.json) (tracked via Git LFS) |
| **GitHub repository** | [SidduKutchula/FRAUD-DETECTION](https://github.com/SidduKutchula/FRAUD-DETECTION) |
| **API documentation** | FastAPI Swagger UI (`/docs`), ReDoc (`/redoc`), OpenAPI JSON (`/openapi.json`), and Section 6 above |
| **Project report** | Full report in [README.md](README.md) and 6-page report in [docs/REPORT.md](docs/REPORT.md) |
| **Working demonstration** | Terminal & API verification screenshots in `docs/` (`output.png`, `result1(a).png`, `result1(b).png`, `predictions.png`) + Section 8 demo steps |
| **Complete architecture explanation** | Section 2 (Offline Training, Online FastAPI + MongoDB Atlas Serving, and Batch CSV Pipelines) |

---

## 10. Conclusion & Future Work

- **Conclusion:** This project delivers a leak-free, imbalanced-aware Credit Card Fraud Detection system using Random Forest (`F1 = 0.8214`), modular Python utilities, robust batch CSV scoring, and a fault-tolerant FastAPI + MongoDB Atlas backend.
- **Future Improvements:**
  1. Dynamic cost-sensitive probability threshold tuning based on false-positive vs. fraud chargeback costs.
  2. Real-time transaction event streaming with Apache Kafka.
  3. Gradient boosting benchmarks (LightGBM / XGBoost) and automated feature-drift retraining pipelines.

For a condensed 6-page academic report format, see [docs/REPORT.md](docs/REPORT.md).
