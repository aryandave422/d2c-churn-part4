# Part 4 – FastAPI Churn Scoring Service

## D2C Customer Churn Intelligence Capstone

---

## Overview

A production-ready FastAPI service that loads a trained churn model and exposes endpoints for the CRM team to get real-time churn risk predictions.

---

## Repository Structure

```
churn-part4/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI app (health, predict, batch_predict)
├── tests/
│   ├── __init__.py
│   └── test_api.py          # 10 API test cases (all passing)
├── data/                    # CSVs (for train_model.py)
├── model.pkl                # Pre-trained model (joblib)
├── metrics.json             # Model metrics
├── train_model.py           # Retrain model from scratch
├── monitoring_plan.md       # Post-deployment monitoring + responsible use
├── Dockerfile               # Docker setup
├── requirements.txt
└── README.md
```

---

## Setup & Run

### Option 1: Local Python

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Retrain model from scratch
python train_model.py

# 3. Start the API
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Option 2: Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

The API will be available at: http://localhost:8000  
Swagger docs: http://localhost:8000/docs

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | API health + model info |
| POST | `/predict` | Score single customer |
| POST | `/batch_predict` | Score up to 500 customers |
| GET | `/model_info` | Model metrics and features |

---

## Sample Request – Single Predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST00042",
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
    "tenure_days": 90
  }'
```

## Sample Response

```json
{
  "customer_id": "CUST00042",
  "churn_probability": 0.7823,
  "predicted_class": 1,
  "risk_level": "high",
  "risk_explanation": "Elevated churn risk due to: no order in 90+ days; inactive on app for 60+ days; 2 unresolved support ticket(s); high product return rate.",
  "threshold_used": 0.3,
  "scored_at": "2024-07-01T10:23:11Z"
}
```

---

## Sample Request – Batch Predict

```bash
curl -X POST http://localhost:8000/batch_predict \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      { "customer_id": "CUST001", "recency_days": 10, "frequency": 8, ... },
      { "customer_id": "CUST002", "recency_days": 200, "frequency": 1, ... }
    ]
  }'
```

---

## Run Tests

```bash
pytest tests/test_api.py -v
```

**All 10 tests pass:**
- Health check
- High/medium/low risk predictions
- Batch predict (3 customers)
- Input validation (invalid rate, missing field)
- Model info endpoint
- Empty batch rejection
- Deterministic predictions

---

## Model Notes

- **Model:** Gradient Boosting Classifier (sklearn)
- **Threshold:** 0.30 (recall-biased — catching churners costs more than false alarms)
- **Test AUC:** 0.7485
- **Features:** 15 pre-snapshot behavioural features
- **Trained on:** Synthetic dataset matching D2C schema (replace with real data via `train_model.py`)

---

## Data Note

To use real data:
1. Place CSVs from Google Drive into `data/`
2. Run `python train_model.py` — regenerates `model.pkl` and `metrics.json`
3. Restart the API — it auto-loads the new model
