"""
D2C Customer Churn Scoring API
Part 4 – FastAPI Churn Scoring Service
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
import joblib
import numpy as np
import pandas as pd
import os
import json
from datetime import datetime

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="D2C Churn Scoring API",
    description="Predicts customer churn probability for a D2C personal-care brand.",
    version="1.0.0",
)

# ── Load model ─────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model.pkl")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "..", "metrics.json")

try:
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH) as f:
        model_metrics = json.load(f)
    THRESHOLD = model_metrics.get("threshold", 0.30)
except Exception as e:
    raise RuntimeError(f"Could not load model: {e}")

FEATURES = [
    "recency_days", "frequency", "monetary_value", "avg_order_value",
    "return_rate", "discount_usage_rate", "categories_bought",
    "ticket_count", "unresolved_tickets",
    "total_sessions", "days_since_last_session",
    "campaign_count", "campaign_open_rate", "campaign_conversion_rate",
    "tenure_days"
]


# ── Schemas ────────────────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    customer_id: Optional[str] = Field(None, example="CUST00042")
    recency_days: float = Field(..., ge=0, le=3650, example=45)
    frequency: float = Field(..., ge=0, le=500, example=6)
    monetary_value: float = Field(..., ge=0, example=3200.0)
    avg_order_value: float = Field(..., ge=0, example=533.0)
    return_rate: float = Field(..., ge=0.0, le=1.0, example=0.1)
    discount_usage_rate: float = Field(..., ge=0.0, le=1.0, example=0.3)
    categories_bought: int = Field(..., ge=0, le=20, example=3)
    ticket_count: float = Field(..., ge=0, example=1.0)
    unresolved_tickets: float = Field(..., ge=0, example=0.0)
    total_sessions: float = Field(..., ge=0, example=18.0)
    days_since_last_session: float = Field(..., ge=0, le=3650, example=20)
    campaign_count: float = Field(..., ge=0, example=3.0)
    campaign_open_rate: float = Field(..., ge=0.0, le=1.0, example=0.5)
    campaign_conversion_rate: float = Field(..., ge=0.0, le=1.0, example=0.2)
    tenure_days: float = Field(..., ge=0, le=3650, example=300)

    @field_validator("return_rate", "discount_usage_rate", "campaign_open_rate", "campaign_conversion_rate")
    @classmethod
    def check_rate_range(cls, v):
        if not (0.0 <= v <= 1.0):
            raise ValueError("Rate fields must be between 0 and 1")
        return v


class PredictionResponse(BaseModel):
    customer_id: Optional[str]
    churn_probability: float
    predicted_class: int
    risk_level: str
    risk_explanation: str
    threshold_used: float
    scored_at: str


class BatchRequest(BaseModel):
    customers: List[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class BatchResponse(BaseModel):
    total: int
    predictions: List[PredictionResponse]


# ── Helpers ────────────────────────────────────────────────────────────────────
def risk_level(prob: float) -> str:
    if prob >= 0.65:
        return "high"
    elif prob >= 0.40:
        return "medium"
    else:
        return "low"


def risk_explanation(features: dict, prob: float) -> str:
    reasons = []
    if features["recency_days"] > 90:
        reasons.append("no order in 90+ days")
    if features["days_since_last_session"] > 60:
        reasons.append("inactive on app for 60+ days")
    if features["unresolved_tickets"] > 0:
        reasons.append(f"{int(features['unresolved_tickets'])} unresolved support ticket(s)")
    if features["return_rate"] > 0.25:
        reasons.append("high product return rate")
    if features["ticket_count"] >= 3:
        reasons.append("multiple support complaints")
    if features["frequency"] <= 1:
        reasons.append("only 1 order on record")
    if not reasons:
        reasons.append("moderate risk based on recent activity patterns")
    return "Elevated churn risk due to: " + "; ".join(reasons) + "." if prob >= THRESHOLD else \
           "Low churn risk — customer shows healthy engagement signals."


def predict_one(cust: CustomerFeatures) -> PredictionResponse:
    row = pd.DataFrame([{f: getattr(cust, f) for f in FEATURES}])
    prob = float(model.predict_proba(row)[0, 1])
    pred = int(prob >= THRESHOLD)
    return PredictionResponse(
        customer_id=cust.customer_id,
        churn_probability=round(prob, 4),
        predicted_class=pred,
        risk_level=risk_level(prob),
        risk_explanation=risk_explanation({f: getattr(cust, f) for f in FEATURES}, prob),
        threshold_used=THRESHOLD,
        scored_at=datetime.utcnow().isoformat() + "Z",
    )


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
def health():
    """Returns API health status and model info."""
    return {
        "status": "ok",
        "model": model_metrics.get("model", "GradientBoostingClassifier"),
        "threshold": THRESHOLD,
        "test_roc_auc": model_metrics.get("test_roc_auc"),
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(customer: CustomerFeatures):
    """
    Score a single customer for churn risk.

    Returns churn probability, predicted class, risk level, and a short explanation.
    """
    try:
        return predict_one(customer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/batch_predict", response_model=BatchResponse, tags=["Prediction"])
def batch_predict(request: BatchRequest):
    """
    Score multiple customers in one call (max 500).

    Returns a list of predictions, one per customer.
    """
    try:
        predictions = [predict_one(c) for c in request.customers]
        return BatchResponse(total=len(predictions), predictions=predictions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.get("/model_info", tags=["Health"])
def model_info():
    """Returns model metrics and feature list."""
    return {
        "model_metrics": model_metrics,
        "features": FEATURES,
        "threshold": THRESHOLD,
    }
