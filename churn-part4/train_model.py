"""
Run this script to retrain and save model.pkl from scratch.
Usage: python train_model.py
"""
import pandas as pd, numpy as np, joblib, json, warnings, os
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

SNAPSHOT_DATE = pd.Timestamp("2024-06-30")
FEATURES = [
    "recency_days","frequency","monetary_value","avg_order_value",
    "return_rate","discount_usage_rate","categories_bought",
    "ticket_count","unresolved_tickets","total_sessions","days_since_last_session",
    "campaign_count","campaign_open_rate","campaign_conversion_rate","tenure_days"
]

snapshot = pd.read_csv("data/modeling_snapshot.csv")
churn    = pd.read_csv("data/churn_labels.csv")
df = snapshot.merge(churn, on="customer_id")

X = df[FEATURES]
y = df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=4,
            learning_rate=0.05, subsample=0.8, random_state=42))
])
pipe.fit(X_train, y_train)

from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
THRESHOLD = 0.30
probs = pipe.predict_proba(X_test)[:,1]
preds = (probs >= THRESHOLD).astype(int)

metrics = {
    "model": "GradientBoostingClassifier", "threshold": THRESHOLD,
    "test_roc_auc": round(roc_auc_score(y_test,probs),4),
    "test_precision": round(precision_score(y_test,preds),4),
    "test_recall": round(recall_score(y_test,preds),4),
    "test_f1": round(f1_score(y_test,preds),4),
    "test_accuracy": round(accuracy_score(y_test,preds),4),
    "features": FEATURES
}
joblib.dump(pipe, "model.pkl")
with open("metrics.json","w") as f: json.dump(metrics,f,indent=2)
print("model.pkl and metrics.json saved.")
print(json.dumps(metrics, indent=2))
