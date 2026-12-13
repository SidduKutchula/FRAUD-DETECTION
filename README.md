
# 💳 Fraud Detection System

A Machine Learning project to detect fraud in credit card transactions.

## 🎯 Project Flow - Without Frontend

creditcard.csv (284,807 Transactions)
        ↓
train.py (Model Training)
        ↓
model.pkl + scaler.pkl (Saved Model)
        ↓
new_data.csv (New Unseen Bills)
        ↓
new_predict.py (Prediction)
        ↓
new_predictions.csv (Result)

## 📁 Folder Structure

FRAUD-DETECTION
├── app.py                 -> Backend API
├── train.py               -> Model Training
├── new_predict.py         -> New Data Prediction
├── creditcard.csv         -> Old Data (Not in GitHub - Too Large)
├── feature_columns.json   -> Columns List
├── model.pkl              -> Trained Model
├── scaler.pkl             -> Scaler
├── samples.json           -> Real Samples
└── README.md

## 🚀 How To Run

### 1. Train The Model
```bash
python train.py
*Output:*
- Random Forest F1: 0.65
- Fraud Recall: 80% (Detects 80 out of 100 frauds)
- Creates: `model.pkl`, `scaler.pkl`, `samples.json`

### 2. Test Backend API
python -m uvicorn app:app --reload
Open in browser:
http://127.0.0.1:8000/samples
### 3. Test On New Data
python -c "import pandas as pd; df=pd.read_csv('creditcard.csv'); legit=df[df.Class==0].sample(50); fraud=df[df.Class==1].sample(50); pd.concat([legit,fraud]).sample(frac=1).drop(columns=['Class']).to_csv('new_data.csv', index=False)"
python new_predict.py
*Output - `new_predictions.csv`:*
Fraud_Probability | Result
0.02 | Legitimate
0.45 | Suspicious
0.94 | Potentially Fraudulent
## 🧠 Models Tested
Model | F1 Score
Logistic Regression | 0.10
**Random Forest** | **0.65** ✅ Selected
Isolation Forest | 0.19
## ⚠️ If Columns Are Not Same?

- Missing columns -> Fill with `0`
- Extra columns -> Drop them
- Different names -> Rename them

## 🛠️ Tech Used
- Python, Pandas, Scikit-learn
- Random Forest Classifier
- FastAPI, Uvicorn