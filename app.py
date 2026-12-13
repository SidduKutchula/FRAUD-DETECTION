from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from datetime import datetime, timezone
import joblib, pandas as pd, json, os

app = FastAPI(title="AI Fraud Detection System", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE = Path(__file__).resolve().parent
model = joblib.load(BASE / "model.pkl")
scaler = joblib.load(BASE / "scaler.pkl")
FEATURES = json.load(open(BASE / "feature_columns.json"))
SAMPLES = json.load(open(BASE / "samples.json")) if (BASE / "samples.json").exists() else {}

# MongoDB - Lekapoyina API aagadu
try:
    from pymongo import MongoClient
    collection = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=2000)["fraud_db"]["predictions"]
except:
    collection = None

class Transaction(BaseModel):
    Time: float; Amount: float
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float
    V14: float; V15: float; V16: float; V17: float; V18: float; V19: float
    V20: float; V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float

@app.get("/")
def home(): return {"message": "Fraud Detection API running"}

@app.get("/samples")
def get_samples(): return SAMPLES

@app.get("/health")
def health(): return {"api":"running","model":"loaded"}

@app.post("/predict")
def predict(data: Transaction):
    try:
        df = pd.DataFrame([data.model_dump()])
        df = df.fillna(0)
        # CORRECT ORDER - Training order
        df = df[FEATURES]
        # CORRECT SCALING - Only Time & Amount
        df[["Time","Amount"]] = scaler.transform(df[["Time","Amount"]])
        prob = float(model.predict_proba(df)[0][1])
        if prob < 0.3: result, risk = "Legitimate", "Low"
        elif prob < 0.7: result, risk = "Suspicious", "Medium"
        else: result, risk = "Potentially Fraudulent", "High"
        saved = False
        if collection is not None:
            try:
                collection.insert_one({"amount": data.Amount, "result": result, "prob": prob, "risk_level": risk, "timestamp": datetime.now(timezone.utc)})
                saved = True
            except: pass
        return {"prediction": result, "fraud_probability": prob, "fraud_percentage": round(prob*100,2), "risk_level": risk, "saved_to_database": saved}
    except Exception as e:
        print("ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))