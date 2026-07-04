# Customer Churn Prediction System

**Teyzix Core Internship - Task ML-2**
Domain: Machine Learning | Difficulty: Intermediate

A complete, end-to-end machine learning system that predicts whether a
customer is likely to stop using a company's service, based on
behavioral, demographic, and engagement data.

---

## Project Structure

```
churn_project/
|-- generate_dataset.py          # Creates the self-generated synthetic dataset
|-- customer_churn_dataset.csv   # 1,815-row dataset (deliverable)
|-- train_model.py               # Data cleaning, EDA, model training & evaluation
|-- app.py                       # Streamlit web prediction interface
|-- predict_cli.py               # Command-line prediction interface (no browser needed)
|-- charts/                      # EDA plots + confusion matrices + ROC curve (PNG)
|-- model/                       # Saved trained model + encoders + scaler
|   |-- best_model.pkl
|   |-- scaler.pkl
|   |-- encoders.pkl
|   |-- feature_cols.pkl
|   |-- best_model_name.pkl
|   `-- results.json             # Metrics for all trained models
`-- README.md
```

## Dataset

Since no public dataset was permitted, a **synthetic but realistic**
dataset of **1,815 customer records** was generated with `generate_dataset.py`.
Churn labels are not random - they are produced from a hidden probability
model driven by satisfaction, tenure, support requests, login activity,
inactivity, spending, and subscription tier, so the data contains genuine,
learnable churn patterns (similar to what a telecom/SaaS company's real
data would look like). The generator also injects realistic messiness:
missing values (~3-5%) and duplicate rows, which are cleaned during
preprocessing.

**Columns:** CustomerID, Age, Gender, City, SubscriptionType,
MonthlySpending, Tenure, NumberOfPurchases, CustomerSupportRequests,
LoginFrequency, LastActivityDate, SatisfactionScore, ChurnStatus (target).

## How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost joblib streamlit
```

### 2. Generate the dataset
```bash
python3 generate_dataset.py
```

### 3. Run the full pipeline (cleaning, EDA, training, evaluation)
```bash
python3 train_model.py
```
This produces the EDA charts in `charts/`, trains three models, prints a
comparison table, and saves the best model to `model/`.

### 4. Launch the prediction interface

**Web app (recommended):**
```bash
streamlit run app.py
```

**Or command line:**
```bash
python3 predict_cli.py
```

## Models Trained

| Model               | Notes |
|---------------------|-------|
| Logistic Regression | Baseline, scaled features, class-balanced |
| Random Forest       | 300 trees, class-balanced |
| XGBoost              | 300 rounds, `scale_pos_weight` for class imbalance |

The pipeline automatically selects the model with the **highest ROC-AUC**
on the held-out test set and saves it for the prediction interface.

## Evaluation Metrics

Accuracy, Precision, Recall, F1 Score, ROC-AUC, and Confusion Matrix are
computed for every model (see `model/results.json` and `charts/`).

## Key Features of the Prediction Interface

- Manual entry of all customer attributes
- Instant churn probability + risk label
- Top 5 contributing factors chart (feature importance / coefficients)
- Works as a Streamlit web app or a plain CLI tool
- **Prediction logging:** every prediction (inputs + result + timestamp) is
  automatically appended to `predictions_log.csv` in the project folder,
  so you have a running history of everyone you've checked. In the
  Streamlit app, expand "Prediction History" at the bottom to view,
  download, or clear the log.

## Bonus Features Implemented

- Feature engineering (engagement score, spend-per-purchase, support-requests-per-month, new-customer flag)
- Feature importance / explainability in the prediction interface
- Multiple model comparison (Logistic Regression vs Random Forest vs XGBoost)
- Class-imbalance handling (`class_weight="balanced"`, `scale_pos_weight`)
- Correlation heatmap and 6 EDA visualizations

## Author Notes

All code, dataset generation logic, and the prediction interface were
built from scratch for this internship task. See `analysis_report.md`
for the full write-up (data preparation, findings, and business
recommendations).
