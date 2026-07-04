"""
train_model.py
---------------
Full pipeline for the Customer Churn Prediction System:
  1. Load & clean data (missing values, duplicates)
  2. Feature engineering + encoding + scaling
  3. Exploratory Data Analysis (saved as PNG charts)
  4. Train/test split
  5. Train multiple models (Logistic Regression, Random Forest, XGBoost)
  6. Evaluate (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)
  7. Save the best model + preprocessing objects for the prediction app
"""

import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

import os
os.makedirs("charts", exist_ok=True)
os.makedirs("model", exist_ok=True)

# =========================================================================
# 1. LOAD & CLEAN DATA
# =========================================================================
df = pd.read_csv("customer_churn_dataset.csv")
print(f"Raw dataset shape: {df.shape}")

# Remove exact duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# Handle missing values
df["SatisfactionScore"] = df["SatisfactionScore"].astype(float)
df["SatisfactionScore"] = df["SatisfactionScore"].fillna(df["SatisfactionScore"].median())

df["MonthlySpending"] = df["MonthlySpending"].astype(float)
df["MonthlySpending"] = df["MonthlySpending"].fillna(df["MonthlySpending"].median())

print(f"Missing values after cleaning:\n{df.isnull().sum().sum()} total")

# =========================================================================
# 2. FEATURE ENGINEERING
# =========================================================================
df["LastActivityDate"] = pd.to_datetime(df["LastActivityDate"])
reference_date = df["LastActivityDate"].max() + pd.Timedelta(days=1)
df["DaysSinceLastActivity"] = (reference_date - df["LastActivityDate"]).dt.days

# Derived features
df["AvgSpendPerPurchase"] = df["MonthlySpending"] / df["NumberOfPurchases"].replace(0, 1)
df["SupportRequestsPerMonth"] = df["CustomerSupportRequests"] / df["Tenure"].replace(0, 1)
df["EngagementScore"] = (df["LoginFrequency"] * 0.5) - (df["DaysSinceLastActivity"] * 0.05)
df["IsNewCustomer"] = (df["Tenure"] <= 3).astype(int)

# Encode target
df["ChurnFlag"] = df["ChurnStatus"].map({"Yes": 1, "No": 0})

# Encode categorical variables
cat_cols = ["Gender", "City", "SubscriptionType"]
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col])
    encoders[col] = le

feature_cols = [
    "Age", "MonthlySpending", "Tenure", "NumberOfPurchases",
    "CustomerSupportRequests", "LoginFrequency", "SatisfactionScore",
    "DaysSinceLastActivity", "AvgSpendPerPurchase", "SupportRequestsPerMonth",
    "EngagementScore", "IsNewCustomer",
    "Gender_enc", "City_enc", "SubscriptionType_enc",
]

X = df[feature_cols]
y = df["ChurnFlag"]

# =========================================================================
# 3. EXPLORATORY DATA ANALYSIS
# =========================================================================
sns.set_style("whitegrid")

# Churn distribution
plt.figure(figsize=(5, 4))
df["ChurnStatus"].value_counts().plot(kind="bar", color=["#4C72B0", "#DD8452"])
plt.title("Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("charts/churn_distribution.png", dpi=120)
plt.close()

# Age distribution by churn
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="Age", hue="ChurnStatus", multiple="stack", bins=20)
plt.title("Age Distribution by Churn Status")
plt.tight_layout()
plt.savefig("charts/age_distribution.png", dpi=120)
plt.close()

# Monthly spending vs churn
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="ChurnStatus", y="MonthlySpending")
plt.title("Monthly Spending by Churn Status")
plt.tight_layout()
plt.savefig("charts/spending_vs_churn.png", dpi=120)
plt.close()

# Satisfaction score vs churn
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="ChurnStatus", y="SatisfactionScore")
plt.title("Satisfaction Score by Churn Status")
plt.tight_layout()
plt.savefig("charts/satisfaction_vs_churn.png", dpi=120)
plt.close()

# Correlation heatmap
plt.figure(figsize=(9, 7))
corr = df[feature_cols + ["ChurnFlag"]].corr()
sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("charts/correlation_heatmap.png", dpi=120)
plt.close()

# Churn rate by subscription type
plt.figure(figsize=(6, 4))
sub_churn = df.groupby("SubscriptionType")["ChurnFlag"].mean().sort_values()
sub_churn.plot(kind="barh", color="#55A868")
plt.title("Churn Rate by Subscription Type")
plt.xlabel("Churn Rate")
plt.tight_layout()
plt.savefig("charts/churn_by_subscription.png", dpi=120)
plt.close()

print("EDA charts saved to charts/")

# =========================================================================
# 4. TRAIN-TEST SPLIT + SCALING
# =========================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# =========================================================================
# 5. TRAIN MULTIPLE MODELS
# =========================================================================
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss", random_state=42
    ),
}

results = {}
trained_models = {}

for name, model in models.items():
    if name == "LogisticRegression":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, probs),
    }
    trained_models[name] = model

    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"charts/confusion_matrix_{name}.png", dpi=120)
    plt.close()

# ROC curves comparison
plt.figure(figsize=(6, 5))
for name, model in trained_models.items():
    if name == "LogisticRegression":
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("charts/roc_curve_comparison.png", dpi=120)
plt.close()

# =========================================================================
# 6. PRINT RESULTS + PICK BEST MODEL
# =========================================================================
results_df = pd.DataFrame(results).T.sort_values("roc_auc", ascending=False)
print("\n===== MODEL COMPARISON =====")
print(results_df.round(4))

best_model_name = results_df.index[0]
best_model = trained_models[best_model_name]
print(f"\nBest model: {best_model_name}")
print("\nClassification report (best model):")
if best_model_name == "LogisticRegression":
    print(classification_report(y_test, best_model.predict(X_test_scaled)))
else:
    print(classification_report(y_test, best_model.predict(X_test)))

# Feature importance (tree-based models)
if best_model_name in ("RandomForest", "XGBoost"):
    importances = pd.Series(best_model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False)
    plt.figure(figsize=(7, 5))
    importances.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title(f"Feature Importance - {best_model_name}")
    plt.tight_layout()
    plt.savefig("charts/feature_importance.png", dpi=120)
    plt.close()
    print("\nTop features:\n", importances.head(8))

# =========================================================================
# 7. SAVE MODEL + PREPROCESSING OBJECTS
# =========================================================================
joblib.dump(best_model, "model/best_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(encoders, "model/encoders.pkl")
joblib.dump(feature_cols, "model/feature_cols.pkl")
joblib.dump(best_model_name, "model/best_model_name.pkl")

with open("model/results.json", "w") as f:
    json.dump({k: {m: float(v) for m, v in vals.items()} for k, vals in results.items()}, f, indent=2)

print("\nModel and preprocessing objects saved to model/")
