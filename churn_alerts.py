"""Churn Alerts: predict which subscription customers are about to leave.
Run: python churn_alerts.py   ->  at_risk.csv + dashboard.html
Replace make_data() with your own CSVs (same columns) to use real data."""
import json
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(42)
FEATURES = ["tenure_months", "monthly_fee", "logins_last30", "support_tickets",
            "late_payments", "days_since_login"]

def make_data(n, labeled=True):
    d = pd.DataFrame({
        "tenure_months": rng.integers(1, 48, n),
        "monthly_fee": rng.choice([199, 499, 999, 1999], n),
        "logins_last30": rng.poisson(14, n),
        "support_tickets": rng.poisson(1.2, n),
        "late_payments": rng.poisson(0.6, n),
        "days_since_login": rng.integers(0, 40, n),
    })
    if labeled:
        z = (-1.2 - 0.04*d.tenure_months - 0.12*d.logins_last30 + 0.45*d.support_tickets
             + 0.7*d.late_payments + 0.06*d.days_since_login + 0.0004*d.monthly_fee + 1.5)
        d["churned"] = (rng.random(n) < 1/(1+np.exp(-z))).astype(int)
    return d

def reasons(r):
    out = []
    if r.logins_last30 < 6: out.append("Low activity")
    if r.days_since_login > 14: out.append("Inactive 2+ weeks")
    if r.support_tickets >= 3: out.append("Many support tickets")
    if r.late_payments >= 2: out.append("Late payments")
    if r.tenure_months < 3: out.append("New customer")
    return ", ".join(out) or "No major flags"

hist = make_data(4000)
X_tr, X_te, y_tr, y_te = train_test_split(hist[FEATURES], hist.churned, test_size=0.25, random_state=1)
model = GradientBoostingClassifier(random_state=1).fit(X_tr, y_tr)
auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
print(f"Model AUC: {auc:.3f}")

cur = make_data(500, labeled=False)
cur.insert(0, "customer_id", [f"C{1000+i}" for i in range(len(cur))])
cur["churn_risk"] = (model.predict_proba(cur[FEATURES])[:, 1] * 100).round(1)
cur["level"] = pd.cut(cur.churn_risk, [-1, 40, 70, 101], labels=["Low", "Medium", "High"]).astype(str)
cur["why"] = cur.apply(reasons, axis=1)
cur["revenue_at_risk"] = (cur.monthly_fee * cur.churn_risk / 100).round(0)
cur = cur.sort_values("churn_risk", ascending=False)
cur.to_csv("at_risk.csv", index=False)

imp = sorted(zip(FEATURES, model.feature_importances_.round(3).tolist()), key=lambda x: -x[1])
payload = {"rows": cur.to_dict("records"), "importance": imp, "auc": round(auc, 3)}
html = open("template.html").read().replace("__DATA__", json.dumps(payload))
open("dashboard.html", "w").write(html)
print("Wrote at_risk.csv and dashboard.html")
