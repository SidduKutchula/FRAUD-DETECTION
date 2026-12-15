"""FastAPI application for real-time Credit Card Fraud Detection with MongoDB logging."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import certifi
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pymongo import DESCENDING, MongoClient
from pymongo.collection import Collection

from predict_function import predict_transaction

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME: str = os.getenv("MONGO_DB", "fraud_db")
MONGO_COLLECTION_NAME: str = "predictions"
_mongo_client: MongoClient[dict[str, Any]] | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage clean MongoClient shutdown so Ctrl+C exits without atexit thread errors."""
    yield
    global _mongo_client
    if _mongo_client is not None:
        _mongo_client.close()
        _mongo_client = None


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time credit card fraud prediction powered by Scikit-learn & FastAPI with MongoDB persistence.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_predictions_collection() -> Collection[dict[str, Any]] | None:
    """Return MongoDB 'predictions' collection via a reusable client, or None if unreachable."""
    global _mongo_client
    try:
        if _mongo_client is None:
            client_kwargs: dict[str, Any] = {
                "serverSelectionTimeoutMS": 5000,
                "connectTimeoutMS": 5000,
                "socketTimeoutMS": 5000,
            }
            if MONGO_URI.startswith("mongodb+srv://"):
                client_kwargs["tlsCAFile"] = certifi.where()
            _mongo_client = MongoClient(MONGO_URI, **client_kwargs)
        _mongo_client.admin.command("ping")
        return _mongo_client[MONGO_DB_NAME][MONGO_COLLECTION_NAME]
    except Exception as exc:
        if _mongo_client is not None:
            _mongo_client.close()
            _mongo_client = None
        logger.warning("MongoDB unavailable (%s). Continuing without DB persistence.", exc)
        return None


class TransactionInput(BaseModel):
    """Input schema for a credit card transaction."""

    Time: float = Field(..., description="Seconds elapsed since first transaction")
    Amount: float = Field(..., ge=0, description="Transaction amount")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0


@app.get("/", tags=["System"])
def home() -> dict[str, str]:
    """Root endpoint with navigation hints."""
    return {"message": "Fraud Detection API running", "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["System"])
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", tags=["Prediction"])
def predict(data: TransactionInput) -> dict[str, Any]:
    """Predict fraud probability for a transaction and log to MongoDB if available."""
    try:
        payload = data.model_dump()
        prediction = predict_transaction(**payload)
    except Exception as exc:
        logger.error("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    timestamp = datetime.now(timezone.utc)
    response: dict[str, Any] = {
        "fraud_probability": prediction["fraud_probability"],
        "result": prediction["result"],
        "saved_to_database": False,
        "timestamp": timestamp.isoformat(),
    }

    collection = get_predictions_collection()
    if collection is None:
        response["warning"] = "MongoDB unavailable; prediction not saved."
        return response

    try:
        collection.insert_one({**payload, **prediction, "timestamp": timestamp})
        response["saved_to_database"] = True
    except Exception as exc:
        logger.warning("Failed to save prediction to MongoDB: %s", exc)
        response["warning"] = "Failed to save prediction to MongoDB."

    return response


@app.get("/predictions", tags=["Analytics"])
def get_recent_predictions() -> dict[str, Any]:
    """Return the last 20 predictions stored in MongoDB."""
    collection = get_predictions_collection()
    if collection is None:
        return {"predictions": [], "warning": "MongoDB unavailable"}

    try:
        items = list(collection.find({}, {"_id": 0}).sort("timestamp", DESCENDING).limit(20))
        for item in items:
            if isinstance(item.get("timestamp"), datetime):
                item["timestamp"] = item["timestamp"].isoformat()
        return {"predictions": items}
    except Exception as exc:
        logger.warning("Failed to fetch predictions from MongoDB: %s", exc)
        return {"predictions": [], "warning": "MongoDB query failed"}


@app.get("/stats", tags=["Analytics"])
def get_stats() -> dict[str, Any]:
    """Return aggregate prediction counts (total, fraud_count, legit_count) from MongoDB."""
    collection = get_predictions_collection()
    if collection is None:
        return {
            "total": 0,
            "fraud_count": 0,
            "legit_count": 0,
            "suspicious_count": 0,
            "warning": "MongoDB unavailable",
        }

    try:
        total = int(collection.count_documents({}))
        fraud_count = int(collection.count_documents({"result": "Potentially Fraudulent"}))
        legit_count = int(collection.count_documents({"result": "Legitimate"}))
        suspicious_count = int(collection.count_documents({"result": "Suspicious"}))
        return {
            "total": total,
            "fraud_count": fraud_count,
            "legit_count": legit_count,
            "suspicious_count": suspicious_count,
        }
    except Exception as exc:
        logger.warning("Failed to fetch stats from MongoDB: %s", exc)
        return {
            "total": 0,
            "fraud_count": 0,
            "legit_count": 0,
            "suspicious_count": 0,
            "warning": "MongoDB query failed",
        }
