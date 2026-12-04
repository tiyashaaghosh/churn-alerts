# Churn Alerts

Predicts which subscription customers are likely to cancel, ranks them by risk, and shows why.

## Run
```
pip install -r requirements.txt
python churn_alerts.py
```
Open `dashboard.html` in your browser. `at_risk.csv` has the full ranked list.

## How it works
1. Generates synthetic customer history (tenure, plan fee, logins, tickets, late payments, inactivity).
2. Trains a Gradient Boosting classifier and reports AUC on a held-out set.
3. Scores current customers, assigns High/Medium/Low risk, and attaches plain-language reasons.
4. Builds a self-contained dashboard with filters, search, and feature importance.

## Use real data
Replace `make_data()` in `churn_alerts.py` with `pd.read_csv(...)` for history (with a `churned` column) and current customers, keeping the same feature columns.

## Ideas to extend
SHAP explanations, email/WhatsApp alerts for high-risk customers, Streamlit app, scheduled daily scoring.
