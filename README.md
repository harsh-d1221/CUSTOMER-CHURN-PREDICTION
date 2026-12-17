# Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to churn, using the IBM Telco Customer Churn dataset. It covers data cleaning, exploratory data analysis, model comparison, threshold optimization, evaluation on a held-out test set and a Streamlit application.

## Problem Statement

When customers cancel their subscriptions, telecom companies lose recurring revenue and may pay more to acquire replacements. This project builds a classification model that identifies customers with a higher likelihood of churn from their account information, services, tenure and billing details.

It predicts the dataset's existing `Churn` label (`Yes` or `No`). It does not predict churn over a defined future time period.

## Results at a Glance

| Metric | Result |
|---|---:|
| Final Model | Logistic Regression (balanced class weights) |
| Decision Threshold | 0.60 |
| Test Accuracy | 76% |
| Churn Precision | 0.54 |
| Churn Recall | 0.71 |
| Churn F1-score | 0.61 |
| ROC-AUC | 0.842 |

The model catches about 7 in 10 customers who churn, but about 46% of the customers it flags would not have left. This trade-off makes sense only if a retention offer is cheap compared with losing a customer, which would need to be validated with real campaign costs.

## Streamlit Application

### Features

- Upload a CSV file of customer records.
- Validate required columns and input values.
- Score each customer and flag those at or above the threshold.
- View the number and share of customers flagged, with a breakdown chart.
- Download the results as a CSV file.

### Input Format

The CSV needs `customerID` and the 19 feature columns used in `Telco-Customer-Churn.csv`. `Churn` is optional. You can upload the included dataset to try the app, but most of those rows were used in training, so this is a demo and not an evaluation.

**Reading the scores:** the churn risk score (0 to 100) ranks customers by risk. It is not the exact probability of leaving, because balanced class weights push scores upward.

### Screenshots

**Application Home**

![Application Home](screenshots/app_home.png)

**Customer Predictions**

![Customer Predictions](screenshots/predictions.png)

**Churn Breakdown**

![Churn Breakdown](screenshots/Prediction%20Breakdown.png)

## Dataset

The [IBM Telco Customer Churn sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv):

- 7,043 customer records and 21 columns
- Target variable: `Churn`
- About 26.5% of customers churned, so the classes are imbalanced

## Technologies Used

Python 3.14.10, NumPy, Pandas, Matplotlib, Scikit-learn, XGBoost, Joblib, Streamlit and Jupyter Notebook.

## Project Structure

```text
CUSTOMER-CHURN-PREDICTION/
├── 01_logistic_regression.ipynb  # Main analysis
├── 02_xgboost_experiment.ipynb   # XGBoost comparison, saves the model
├── Telco-Customer-Churn.csv
├── app.py
├── model.joblib
├── requirements.txt
├── README.md
└── screenshots/
    ├── app_home.png
    ├── predictions.png
    └── Prediction Breakdown.png
```

## Setup and Installation

```bash
git clone https://github.com/harsh-d1221/CUSTOMER-CHURN-PREDICTION.git
cd CUSTOMER-CHURN-PREDICTION
python3 -m venv .venv          # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`model.joblib` was saved with scikit-learn 1.9.1, which `requirements.txt` pins.

## Running the Application

```bash
streamlit run app.py
```

## Running the Notebooks

```bash
jupyter notebook
```

Run `01_logistic_regression.ipynb` for the main analysis. `02_xgboost_experiment.ipynb` compares XGBoost against it and overwrites `model.joblib`.

## Machine Learning Workflow

1. Load the data and convert `TotalCharges` to numbers.
2. Fill the 11 missing `TotalCharges` values with 0 (all have `tenure = 0`).
3. Make a stratified 80/20 train/test split.
4. Explore the training data.
5. Scale numerical features and one-hot encode categorical features inside a pipeline.
6. Compare models with 5-fold stratified cross-validation, using class weights for imbalance.
7. Choose the decision threshold from out-of-fold training predictions.
8. Evaluate on the held-out test set.
9. Save the model with Joblib and serve it with Streamlit.

## Model Comparison

Cross-validation on the training data (churn class):

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.653 | 0.543 | 0.592 | 0.846 |
| Balanced Logistic Regression | 0.517 | 0.801 | 0.628 | 0.846 |
| Balanced Random Forest | 0.568 | 0.640 | 0.602 | 0.823 |
| Tuned XGBoost | 0.518 | 0.822 | 0.635 | 0.850 |

Tuned XGBoost gained 0.007 in F1 over balanced Logistic Regression, below the predefined 0.01 needed to justify the more complex model. Logistic Regression was selected for its simplicity and interpretability.

## Threshold Optimization

Thresholds from 0.20 to 0.80, in steps of 0.05, were evaluated on out-of-fold training predictions. Selected rows:

| Threshold | Precision | Recall | F1-score | Customers Flagged |
|---|---:|---:|---:|---:|
| 0.50 | 0.517 | 0.801 | 0.628 | 41.1% |
| **0.60** | **0.572** | **0.719** | **0.637** | **33.4%** |
| 0.70 | 0.629 | 0.593 | 0.610 | 25.0% |

0.60 gave the highest F1-score.

## Final Test Results

Held-out test set of 1,409 customers, threshold 0.60:

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 810 | 225 |
| Actual Yes | 110 | 264 |

### XGBoost on the Same Test Set

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Balanced Logistic Regression | 0.540 | 0.706 | 0.612 | 0.842 |
| Tuned XGBoost | 0.563 | 0.727 | 0.635 | 0.848 |

XGBoost scored slightly higher, but with only 374 churners in the test set the gap is small. The final model was chosen by the cross-validation rule, not by test results.

## Key Drivers of Churn

- Month-to-month contracts
- Fiber optic internet service
- Shorter customer tenure

These are associations in the data, not proof of causation.

## Limitations

- This is a sample dataset and may not represent real telecom customers.
- It has no observation date or future churn window.
- The threshold maximizes F1, not actual retention value.
- Logistic Regression hyperparameters were not tuned, and XGBoost used a small grid.

## Future Improvements

- Evaluate on newer telecom data.
- Calibrate probabilities.
- Choose the threshold from real retention costs.
- Explore more feature engineering.
- Monitor performance as new data arrives.