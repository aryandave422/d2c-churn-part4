# Monitoring Plan & Responsible Use Guide

## D2C Churn Scoring API – Post-Deployment Monitoring

---

## 1. What to Monitor

### A. Data Drift (Weekly)
| Signal | Method | Alert Threshold |
|--------|--------|----------------|
| `recency_days` distribution | KS-test vs training | p < 0.05 |
| `total_sessions` distribution | KS-test vs training | p < 0.05 |
| `ticket_count` mean | Z-test | >2 std deviations |
| Input feature nulls | Count per field | >5% null in any feature |

**Tool:** Use `scipy.stats.ks_2samp` on weekly scoring batches vs training data.

---

### B. Prediction Distribution (Daily)
| Metric | Alert |
|--------|-------|
| Mean churn probability | Alert if shifts >5% week-over-week |
| % scored as "high risk" | Alert if >35% (model may be degrading) |
| % scored as "low risk" | Alert if >80% (model too conservative) |

Log every prediction with timestamp, customer_id, churn_probability, predicted_class.

---

### C. Business Outcomes (Monthly)
| Metric | How to Compute |
|--------|---------------|
| Realized AUC | Match predictions to actual 60-day churn outcomes |
| Precision@Top10% | Did top-decile predicted churners actually churn? |
| Campaign ROI lift | Compare retention rate: intervened vs not-intervened |

**Retraining trigger:** If realized AUC drops below 0.65, retrain on fresh data.

---

### D. API Health (Real-time)
| Metric | Alert |
|--------|-------|
| Response time (p95) | >500ms |
| Error rate | >1% of requests returning 5xx |
| Null/invalid inputs | >2% of requests failing validation |

Use any APM tool (Datadog, Prometheus, or simple request logging).

---

### E. Retraining Schedule
| Trigger | Action |
|---------|--------|
| Monthly (scheduled) | Evaluate realized AUC on last 60 days |
| AUC < 0.65 | Trigger immediate retraining |
| Major product change | Retrain (e.g. new category launched) |
| Seasonal shift (e.g. festival season) | Consider seasonal model or recalibration |

---

## 2. Responsible Use Guidelines

### The retention team SHOULD:
- Use churn scores as one input among many, not the sole decision factor
- Combine model output with CS context before contacting high-ticket customers
- Prioritise recall — missing a churner costs more than a false alarm
- Test interventions on a holdout group to measure true model lift
- Re-evaluate the model every quarter against real outcomes

### The retention team SHOULD NOT:
- Automatically send discounts to every customer above threshold — this trains customers to wait for offers
- Use churn scores to deny service, downgrade tiers, or reduce support priority
- Share raw churn probabilities with customers ("we think you'll leave")
- Rely on the model during major promotional events when recency signals are distorted
- Use the API for B2B accounts — model was trained on D2C behaviour only

### Privacy & Fairness:
- Churn scores must not be used as proxies for demographic targeting
- Age is a weak feature; scores must not be used to age-discriminate in offers
- All scoring data must be stored securely and not shared externally
- Customers have the right to request that their data not be used for profiling (honour opt-outs)

---

## 3. Sample Logging Schema

```json
{
  "log_type": "churn_prediction",
  "timestamp": "2024-07-01T10:23:11Z",
  "customer_id": "CUST00042",
  "churn_probability": 0.67,
  "predicted_class": 1,
  "risk_level": "high",
  "threshold": 0.30,
  "model_version": "1.0.0",
  "actual_churn_60d": null
}
```

`actual_churn_60d` is back-filled after 60 days to compute realized AUC.

---

## 4. Incident Response

| Incident | Response |
|----------|----------|
| API returns 5xx for >5% requests | Roll back to last stable model.pkl |
| Mean score spikes >20% overnight | Investigate feature pipeline — likely data issue |
| Realized AUC < 0.60 | Immediate retrain on last 6 months data |
| Data breach | Follow DPDP Act 2023 disclosure requirements |
