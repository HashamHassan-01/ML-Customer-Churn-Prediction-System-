"""
generate_dataset.py
--------------------
Creates a realistic synthetic customer dataset for the Customer Churn
Prediction task. The churn label is generated using a hidden probability
model (based on tenure, satisfaction, support requests, spending, login
frequency, etc.) so that real, learnable patterns exist in the data -
not random noise.

Output: customer_churn_dataset.csv  (1,800 records)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N = 1800  # number of customer records (> 1500 required)

cities = ["Karachi", "Lahore", "Islamabad", "Faisalabad", "Rawalpindi",
          "Multan", "Peshawar", "Quetta", "Hyderabad", "Sialkot"]

subscription_types = ["Basic", "Standard", "Premium"]
genders = ["Male", "Female", "Other"]

# ---- Base attributes -------------------------------------------------
customer_id = [f"CUST{100000+i}" for i in range(N)]
age = np.random.randint(18, 70, size=N)
gender = np.random.choice(genders, size=N, p=[0.48, 0.48, 0.04])
city = np.random.choice(cities, size=N)
subscription_type = np.random.choice(subscription_types, size=N, p=[0.45, 0.35, 0.20])

# Tenure in months (how long they've been a customer)
tenure = np.random.exponential(scale=18, size=N).astype(int)
tenure = np.clip(tenure, 0, 72)

# Monthly spending correlated with subscription type
base_spend = {"Basic": 800, "Standard": 1800, "Premium": 3500}
monthly_spending = np.array([
    max(200, np.random.normal(base_spend[s], base_spend[s] * 0.25))
    for s in subscription_type
]).round(2)

number_of_purchases = np.random.poisson(lam=(tenure / 3 + 1)).astype(int)
number_of_purchases = np.clip(number_of_purchases, 0, 200)

customer_support_requests = np.random.poisson(lam=2.0, size=N)
customer_support_requests = np.clip(customer_support_requests, 0, 25)

login_frequency = np.random.poisson(lam=12, size=N)  # logins per month
login_frequency = np.clip(login_frequency, 0, 60)

# Last activity date: more recent for engaged customers
days_since_last_activity = np.random.exponential(scale=20, size=N).astype(int)
days_since_last_activity = np.clip(days_since_last_activity, 0, 365)
today = datetime(2026, 6, 20)
last_activity_date = [
    (today - timedelta(days=int(d))).strftime("%Y-%m-%d")
    for d in days_since_last_activity
]

satisfaction_score = np.clip(
    np.random.normal(6.5, 2.0, size=N), 1, 10
).round(1)

# ---- Introduce some missing values & duplicates (realistic messiness) -
missing_idx = np.random.choice(N, size=int(N * 0.03), replace=False)
satisfaction_score = satisfaction_score.astype(object)
for idx in missing_idx:
    satisfaction_score[idx] = np.nan

missing_idx2 = np.random.choice(N, size=int(N * 0.02), replace=False)
monthly_spending = monthly_spending.astype(object)
for idx in missing_idx2:
    monthly_spending[idx] = np.nan

# ---- Hidden churn probability model -----------------------------------
def churn_probability(i):
    p = 0.08  # base churn rate

    # Low satisfaction increases churn (strongest driver)
    sat = satisfaction_score[i]
    sat_val = 6.5 if pd.isna(sat) else float(sat)
    p += (10 - sat_val) * 0.075

    # Short tenure increases churn (new customers churn more)
    p += max(0, (12 - tenure[i]) * 0.02)

    # High support requests increase churn (frustration signal)
    p += customer_support_requests[i] * 0.035

    # Low login frequency increases churn (disengagement)
    p += max(0, (8 - login_frequency[i]) * 0.025)

    # Long inactivity increases churn (strong driver)
    p += min(days_since_last_activity[i] / 365, 1) * 0.40

    # Higher spending reduces churn (invested customers stay)
    spend = monthly_spending[i]
    spend_val = 1800 if pd.isna(spend) else float(spend)
    p -= min(spend_val / 6000, 0.20)

    # Basic plan churns more than Premium
    if subscription_type[i] == "Basic":
        p += 0.08
    elif subscription_type[i] == "Premium":
        p -= 0.08

    return float(np.clip(p, 0.02, 0.97))

probs = np.array([churn_probability(i) for i in range(N)])
churn_status = np.array(["Yes" if np.random.random() < p else "No" for p in probs])

df = pd.DataFrame({
    "CustomerID": customer_id,
    "Age": age,
    "Gender": gender,
    "City": city,
    "SubscriptionType": subscription_type,
    "MonthlySpending": monthly_spending,
    "Tenure": tenure,
    "NumberOfPurchases": number_of_purchases,
    "CustomerSupportRequests": customer_support_requests,
    "LoginFrequency": login_frequency,
    "LastActivityDate": last_activity_date,
    "SatisfactionScore": satisfaction_score,
    "ChurnStatus": churn_status,
})

# ---- Inject some duplicate rows (to be cleaned in preprocessing) ------
dup_rows = df.sample(15, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

df.to_csv("customer_churn_dataset.csv", index=False)
print(f"Dataset created: customer_churn_dataset.csv  ({len(df)} rows)")
print(df["ChurnStatus"].value_counts(normalize=True))
