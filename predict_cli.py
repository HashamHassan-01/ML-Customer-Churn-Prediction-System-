"""
predict_cli.py
---------------
Command-line prediction interface for the Customer Churn Prediction System.
Run with:  python3 predict_cli.py
"""

import os
import joblib
import pandas as pd
from datetime import date, datetime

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


def load_artifacts():
    model = joblib.load("model/best_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    encoders = joblib.load("model/encoders.pkl")
    feature_cols = joblib.load("model/feature_cols.pkl")
    model_name = joblib.load("model/best_model_name.pkl")
    return model, scaler, encoders, feature_cols, model_name


def ask(prompt, cast=float):
    while True:
        try:
            return cast(input(prompt).strip())
        except ValueError:
            print("Invalid input, try again.")


def ask_choice(prompt, choices):
    print(prompt, "Options:", ", ".join(choices))
    while True:
        val = input("> ").strip()
        if val in choices:
            return val
        print("Please choose one of:", ", ".join(choices))


def main():
    model, scaler, encoders, feature_cols, model_name = load_artifacts()
    print(f"=== Customer Churn Predictor (model: {model_name}) ===\n")

    age = ask("Age: ", int)
    gender = ask_choice("Gender:", list(encoders["Gender"].classes_))
    city = ask_choice("City:", list(encoders["City"].classes_))
    subscription_type = ask_choice("Subscription Type:", list(encoders["SubscriptionType"].classes_))
    monthly_spending = ask("Monthly Spending: ", float)
    tenure = ask("Tenure (months): ", int)
    number_of_purchases = ask("Number of Purchases: ", int)
    support_requests = ask("Customer Support Requests: ", int)
    login_frequency = ask("Login Frequency (per month): ", int)
    satisfaction_score = ask("Satisfaction Score (1-10): ", float)
    days_since_last_activity = ask("Days Since Last Activity: ", int)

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
    X_for_model = scaler.transform(X_input) if model_name == "LogisticRegression" else X_input

    churn_prob = model.predict_proba(X_for_model)[0, 1]
    churn_pred = model.predict(X_for_model)[0]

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
        "DaysSinceLastActivity": days_since_last_activity,
    }
    log_prediction(raw_inputs, churn_prob, churn_pred)

    print("\n--- Prediction Result ---")
    print(f"Churn Probability: {churn_prob:.1%}")
    print("Prediction: HIGH RISK OF CHURN" if churn_pred == 1 else "Prediction: LIKELY TO STAY")
    print(f"(Saved to {LOG_FILE})")

    if model_name in ("RandomForest", "XGBoost"):
        importances = pd.Series(model.feature_importances_, index=feature_cols)
        print("\nTop contributing factors:")
        print(importances.sort_values(ascending=False).head(5).to_string())


if __name__ == "__main__":
    main()
