"""
API Test Cases for D2C Churn Scoring Service
Run with: pytest tests/test_api.py -v
"""
import pytest
from fastapi.testclient import TestClient
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.main import app

client = TestClient(app)

# ── Sample payloads ────────────────────────────────────────────────────────────
HIGH_RISK_CUSTOMER = {
    "customer_id": "CUST_TEST_HIGH",
    "recency_days": 180,
    "frequency": 1,
    "monetary_value": 200.0,
    "avg_order_value": 200.0,
    "return_rate": 0.5,
    "discount_usage_rate": 0.8,
    "categories_bought": 1,
    "ticket_count": 4,
    "unresolved_tickets": 2,
    "total_sessions": 2,
    "days_since_last_session": 150,
    "campaign_count": 5,
    "campaign_open_rate": 0.1,
    "campaign_conversion_rate": 0.0,
    "tenure_days": 90,
}

LOW_RISK_CUSTOMER = {
    "customer_id": "CUST_TEST_LOW",
    "recency_days": 5,
    "frequency": 12,
    "monetary_value": 8500.0,
    "avg_order_value": 708.0,
    "return_rate": 0.0,
    "discount_usage_rate": 0.1,
    "categories_bought": 4,
    "ticket_count": 0,
    "unresolved_tickets": 0,
    "total_sessions": 40,
    "days_since_last_session": 3,
    "campaign_count": 3,
    "campaign_open_rate": 0.8,
    "campaign_conversion_rate": 0.5,
    "tenure_days": 720,
}

MEDIUM_RISK_CUSTOMER = {
    "customer_id": "CUST_TEST_MED",
    "recency_days": 55,
    "frequency": 3,
    "monetary_value": 1200.0,
    "avg_order_value": 400.0,
    "return_rate": 0.1,
    "discount_usage_rate": 0.4,
    "categories_bought": 2,
    "ticket_count": 1,
    "unresolved_tickets": 0,
    "total_sessions": 10,
    "days_since_last_session": 40,
    "campaign_count": 2,
    "campaign_open_rate": 0.5,
    "campaign_conversion_rate": 0.2,
    "tenure_days": 200,
}


# ── Test 1: Health check ───────────────────────────────────────────────────────
def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "model" in data
    assert "threshold" in data
    assert "test_roc_auc" in data


# ── Test 2: Single predict – high risk ────────────────────────────────────────
def test_predict_high_risk():
    res = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    assert res.status_code == 200
    data = res.json()
    assert "churn_probability" in data
    assert "predicted_class" in data
    assert "risk_level" in data
    assert "risk_explanation" in data
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["predicted_class"] in [0, 1]
    assert data["risk_level"] in ["low", "medium", "high"]
    assert data["customer_id"] == "CUST_TEST_HIGH"
    print(f"\n[HIGH RISK] prob={data['churn_probability']}, class={data['predicted_class']}, level={data['risk_level']}")


# ── Test 3: Single predict – low risk ─────────────────────────────────────────
def test_predict_low_risk():
    res = client.post("/predict", json=LOW_RISK_CUSTOMER)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    print(f"\n[LOW RISK] prob={data['churn_probability']}, class={data['predicted_class']}, level={data['risk_level']}")


# ── Test 4: Single predict – medium risk ──────────────────────────────────────
def test_predict_medium_risk():
    res = client.post("/predict", json=MEDIUM_RISK_CUSTOMER)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    print(f"\n[MED RISK] prob={data['churn_probability']}, class={data['predicted_class']}, level={data['risk_level']}")


# ── Test 5: Batch predict ─────────────────────────────────────────────────────
def test_batch_predict():
    payload = {"customers": [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER, MEDIUM_RISK_CUSTOMER]}
    res = client.post("/batch_predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 3
    assert len(data["predictions"]) == 3
    for pred in data["predictions"]:
        assert 0.0 <= pred["churn_probability"] <= 1.0
        assert pred["predicted_class"] in [0, 1]
    print(f"\n[BATCH] Scores: {[p['churn_probability'] for p in data['predictions']]}")


# ── Test 6: Input validation – bad return_rate ────────────────────────────────
def test_invalid_return_rate():
    bad = HIGH_RISK_CUSTOMER.copy()
    bad["return_rate"] = 1.5  # invalid
    res = client.post("/predict", json=bad)
    assert res.status_code == 422  # Unprocessable Entity


# ── Test 7: Input validation – missing required field ─────────────────────────
def test_missing_field():
    bad = HIGH_RISK_CUSTOMER.copy()
    del bad["recency_days"]
    res = client.post("/predict", json=bad)
    assert res.status_code == 422


# ── Test 8: Model info endpoint ───────────────────────────────────────────────
def test_model_info():
    res = client.get("/model_info")
    assert res.status_code == 200
    data = res.json()
    assert "features" in data
    assert "threshold" in data
    assert len(data["features"]) == 15


# ── Test 9: Batch with empty list fails ───────────────────────────────────────
def test_batch_empty_fails():
    res = client.post("/batch_predict", json={"customers": []})
    assert res.status_code == 422


# ── Test 10: Prediction is deterministic ──────────────────────────────────────
def test_prediction_deterministic():
    r1 = client.post("/predict", json=MEDIUM_RISK_CUSTOMER).json()
    r2 = client.post("/predict", json=MEDIUM_RISK_CUSTOMER).json()
    assert r1["churn_probability"] == r2["churn_probability"]
    assert r1["predicted_class"] == r2["predicted_class"]
