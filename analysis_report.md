# Customer Churn Prediction System - Analysis Report

**Teyzix Core Internship, Task ML-2**

## 1. Dataset Description

A self-generated dataset of **1,815 customer records** (1,800 unique +
15 injected duplicates for cleaning practice) was created to simulate a
subscription-based business (SaaS/telecom-style). It includes:

- Demographics: Age, Gender, City
- Subscription details: SubscriptionType, MonthlySpending, Tenure
- Behavior: NumberOfPurchases, CustomerSupportRequests, LoginFrequency,
  LastActivityDate
- Experience: SatisfactionScore (1-10)
- Target: ChurnStatus (Yes/No)

Churn labels were generated from a probabilistic model combining
satisfaction, inactivity, support-request frequency, tenure, spending,
and subscription tier - so the dataset reflects believable, causally
grounded churn behavior rather than random labels. Overall churn rate:
**~38%**, a realistic moderate-to-high churn scenario.

## 2. Data Preparation Process

- **Duplicates:** 15 exact duplicate rows were identified and removed.
- **Missing values:** `SatisfactionScore` (~3%) and `MonthlySpending`
  (~2%) had missing entries, imputed using the column median.
- **Categorical encoding:** Gender, City, and SubscriptionType were
  label-encoded.
- **Scaling:** StandardScaler applied for the Logistic Regression model
  (tree-based models used raw features, which do not require scaling).
- **Train/test split:** 80/20 stratified split to preserve the churn/non-churn
  ratio in both sets.

## 3. Feature Engineering

Four engineered features were added to capture behavior not obvious from
raw columns:

| Feature | Description |
|---|---|
| `DaysSinceLastActivity` | Days between last login/activity and the reference date - a strong disengagement signal |
| `AvgSpendPerPurchase` | MonthlySpending / NumberOfPurchases - spending efficiency |
| `SupportRequestsPerMonth` | Support tickets normalized by tenure - frustration rate rather than raw count |
| `EngagementScore` | Composite of login frequency and recency of activity |
| `IsNewCustomer` | Flag for customers with <=3 months tenure (higher churn risk group) |

## 4. Exploratory Data Analysis - Key Observations

(See `charts/` for all visualizations.)

- **Churn distribution:** ~38% of customers churned - a moderate class
  imbalance addressed with class weighting during training.
- **Satisfaction score** shows a clear separation between churned and
  retained customers - churned customers report notably lower scores.
- **Monthly spending**: retained customers tend to spend more on average,
  suggesting more invested customers are stickier.
- **Subscription type**: Basic-tier customers churn at a visibly higher
  rate than Premium-tier customers.
- **Correlation heatmap** confirms `SatisfactionScore`,
  `DaysSinceLastActivity`, and `CustomerSupportRequests` are the
  features most correlated with churn.

## 5. Model Selection & Evaluation

Three classifiers were trained and compared: Logistic Regression, Random
Forest, and XGBoost, all with class-imbalance handling.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.697 | 0.584 | 0.691 | 0.633 | **0.725** |
| Random Forest | 0.653 | 0.541 | 0.537 | 0.539 | 0.693 |
| XGBoost | 0.608 | 0.483 | 0.522 | 0.502 | 0.649 |

**Logistic Regression was selected as the best model**, achieving the
highest ROC-AUC (0.725) and the best recall (0.691) on the churn class -
important because missing an at-risk customer (a false negative) is
usually costlier to the business than a false alarm. Full confusion
matrices and the ROC curve comparison are saved in `charts/`.

## 6. Key Findings

1. **Satisfaction score is the single strongest churn predictor.**
   Customers who churn report substantially lower satisfaction on
   average.
2. **Disengagement precedes churn.** Long gaps since last activity and
   low login frequency are strong warning signs, often visible weeks
   before a customer formally cancels.
3. **Support friction matters.** Customers with a high number of support
   requests relative to their tenure churn more often - likely a signal
   of unresolved issues.
4. **Entry-tier customers are the highest-risk segment.** Basic-plan
   subscribers churn more than Standard or Premium subscribers, and new
   customers (<=3 months) are disproportionately likely to leave.
5. **Linear model outperformed tree ensembles here**, suggesting the
   underlying churn drivers in this dataset are largely additive rather
   than highly non-linear/interactive - consistent with how the churn
   probabilities were constructed.

## 7. Business Recommendations

- **Proactive outreach:** Trigger a retention workflow (email, discount,
  check-in call) when a customer's `DaysSinceLastActivity` exceeds ~30
  days or satisfaction drops below 5.
- **Fix support pain points first:** Customers with elevated support
  requests per month are a high-priority segment for support-quality
  investigation, not just retention offers.
- **Onboarding investment:** Since new customers (<=3 months tenure)
  churn more, strengthen onboarding communication and early-value
  delivery in the first 90 days.
- **Tiered retention strategy:** Basic-tier customers warrant lighter,
  cheaper interventions (in-app nudges); Premium customers, being fewer
  and higher-value, justify white-glove retention outreach.
- **Continuous monitoring:** Retrain the model periodically as new
  customer data accumulates, since churn drivers can shift with product
  or pricing changes.

## 8. Limitations

- The dataset is synthetically generated; while designed to reflect
  believable relationships, it does not capture the full complexity or
  noise of real customer data.
- Model performance (ROC-AUC ~0.73) leaves room for improvement with
  hyperparameter tuning, richer features (e.g. transaction-level data),
  or a larger dataset.
