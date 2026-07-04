"""
app.py
-------
Streamlit prediction interface for the Customer Churn Prediction System.
Run with:  streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datetime import date, datetime

st.set_page_config(page_title="Customer Churn Predictor", page_icon=":bar_chart:", layout="centered")

LOG_FILE = "predictions_log.csv"


def log_prediction(row: dict, churn_prob: float, churn_pred: int):
    """Append a single prediction (inputs + result) to a local CSV log."""
    log_row = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **row,
        "ChurnProbability": round(float(churn_prob), 4),
        "PredictedChurn": "Yes" if churn_pred == 1 else "No",
    }
    log_df = pd.DataFrame([log_row])
    file_exists = os.path.isfile(LOG_FILE)
    log_df.to_csv(LOG_FILE, mode="a", header=not file_exists, index=False)


# ---- Load model + preprocessing objects --------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model/best_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    encoders = joblib.load("model/encoders.pkl")
    feature_cols = joblib.load("model/feature_cols.pkl")
    model_name = joblib.load("model/best_model_name.pkl")
    return model, scaler, encoders, feature_cols, model_name

model, scaler, encoders, feature_cols, model_name = load_artifacts()

st.title("Customer Churn Prediction System")
st.caption(f"Model in use: **{model_name}**")
st.write("Enter customer details below to predict churn probability.")

# ---- Input form ----------------------------------------------------------
with st.form("customer_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=90, value=35)
        gender = st.selectbox("Gender", list(encoders["Gender"].classes_))
        city = st.selectbox("City", list(encoders["City"].classes_))
        subscription_type = st.selectbox(
            "Subscription Type", list(encoders["SubscriptionType"].classes_)
        )
        monthly_spending = st.number_input(
            "Monthly Spending", min_value=0.0, value=1800.0, step=50.0
        )
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)

    with col2:
        number_of_purchases = st.number_input("Number of Purchases", min_value=0, value=10)
        support_requests = st.number_input("Customer Support Requests", min_value=0, value=2)
        login_frequency = st.number_input("Login Frequency (per month)", min_value=0, value=12)
        satisfaction_score = st.slider("Satisfaction Score", 1.0, 10.0, 6.5, 0.1)
        last_activity_date = st.date_input("Last Activity Date", value=date(2026, 6, 15))

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    reference_date = date(2026, 6, 21)
    days_since_last_activity = (reference_date - last_activity_date).days
    days_since_last_activity = max(days_since_last_activity, 0)

    avg_spend_per_purchase = monthly_spending / max(number_of_purchases, 1)
    support_requests_per_month = support_requests / max(tenure, 1)
    engagement_score = (login_frequency * 0.5) - (days_since_last_activity * 0.05)
    is_new_customer = 1 if tenure <= 3 else 0

    row = {
        "Age": age,
        "MonthlySpending": monthly_spending,
        "Tenure": tenure,
        "NumberOfPurchases": number_of_purchases,
        "CustomerSupportRequests": support_requests,
        "LoginFrequency": login_frequency,
        "SatisfactionScore": satisfaction_score,
        "DaysSinceLastActivity": days_since_last_activity,
        "AvgSpendPerPurchase": avg_spend_per_purchase,
        "SupportRequestsPerMonth": support_requests_per_month,
        "EngagementScore": engagement_score,
        "IsNewCustomer": is_new_customer,
        "Gender_enc": encoders["Gender"].transform([gender])[0],
        "City_enc": encoders["City"].transform([city])[0],
        "SubscriptionType_enc": encoders["SubscriptionType"].transform([subscription_type])[0],
    }

    X_input = pd.DataFrame([row])[feature_cols]

    if model_name == "LogisticRegression":
        X_for_model = scaler.transform(X_input)
    else:
        X_for_model = X_input

    churn_prob = model.predict_proba(X_for_model)[0, 1]
    churn_pred = model.predict(X_for_model)[0]

    # Log this prediction with human-readable inputs
    raw_inputs = {
        "Age": age,
        "Gender": gender,
        "City": city,
        "SubscriptionType": subscription_type,
        "MonthlySpending": monthly_spending,
        "Tenure": tenure,
        "NumberOfPurchases": number_of_purchases,
        "CustomerSupportRequests": support_requests,
        "LoginFrequency": login_frequency,
        "SatisfactionScore": satisfaction_score,
        "LastActivityDate": str(last_activity_date),
    }
    log_prediction(raw_inputs, churn_prob, churn_pred)

    st.subheader("Prediction Result")
    if churn_pred == 1:
        st.error(f"High risk of churn - probability: {churn_prob:.1%}")
    else:
        st.success(f"Likely to stay - churn probability: {churn_prob:.1%}")

    st.progress(min(int(churn_prob * 100), 100))

    # ---- Contributing factors ----
    st.subheader("Key Contributing Factors")
    if model_name in ("RandomForest", "XGBoost"):
        importances = pd.Series(model.feature_importances_, index=feature_cols)
        top_factors = importances.sort_values(ascending=False).head(5)
        st.bar_chart(top_factors)
    else:
        coefs = pd.Series(model.coef_[0], index=feature_cols)
        top_factors = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(5)
        st.bar_chart(top_factors)

    st.caption(
        "Positive values push the customer toward churn; negative values push toward retention."
    )

st.divider()

with st.expander("Prediction History (saved to predictions_log.csv)"):
    if os.path.isfile(LOG_FILE):
        history_df = pd.read_csv(LOG_FILE)
        st.dataframe(history_df.iloc[::-1], use_container_width=True)  # newest first
        st.download_button(
            "Download full history as CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="predictions_log.csv",
            mime="text/csv",
        )
        if st.button("Clear history"):
            os.remove(LOG_FILE)
            st.rerun()
    else:
        st.write("No predictions logged yet. Make a prediction above to start the log.")

st.caption(
    "Teyzix Core Internship - ML-2: Customer Churn Prediction System. "
    "Model trained on a self-generated synthetic dataset of 1,800+ customer records."
)
