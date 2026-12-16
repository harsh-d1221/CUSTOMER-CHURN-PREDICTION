# Customer Churn Prediction

A machine learning project that predicts which telecom customers are likely to leave, using the IBM Telco Customer Churn sample dataset. The goal is to predict the `Churn` label provided in the dataset and to evaluate the model honestly, using cross-validation for model and threshold choices and a held-out test set for the final result.

## Results at a glance

| | |
|---|---|
| Final model | Logistic Regression with `class_weight="balanced"` |
| Decision threshold | 0.60 (best cross-validated F1 on training data) |
| Test set, churn class | Precision **0.54**, Recall **0.71**, F1 **0.61** |
| Test set ROC-AUC | **0.84** |

It includes a Streamlit app that scores an uploaded CSV of customers.

The model catches about 7 in 10 customers who churn, but roughly 46% of the customers it flags would not have left. This is a reasonable trade-off if a retention offer is cheap compared with losing a customer.

## Dataset

The dataset contains 7,043 customer records and 21 columns, including customer services, account details, charges, and the `Churn` target (`Yes` or `No`). About 26.5% of customers churn, so the classes are imbalanced and plain accuracy would be misleading.

Source:

- [IBM Telco Customer Churn dataset (GitHub)](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
- [Raw CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

## Project files

```text
CUSTOMER-CHURN-PREDICTION/
├── 01_logistic_regression.ipynb  # Main analysis: logistic regression pipeline
├── 02_xgboost_experiment.ipynb   # XGBoost vs logistic regression, saves the model
├── app.py                        # Streamlit app for scoring customers
├── model.joblib                  # Saved pipeline and decision threshold
├── README.md
├── requirements.txt              # Python dependencies
└── Telco-Customer-Churn.csv      # IBM Telco churn dataset
```

## Setup

```bash
git clone https://github.com/harsh-d1221/CUSTOMER-CHURN-PREDICTION.git
cd CUSTOMER-CHURN-PREDICTION
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`model.joblib` was saved with scikit-learn 1.9.1. If it fails to load or warns about versions, run `python -m pip install scikit-learn==1.9.1`.

## Run the app

```bash
streamlit run app.py
```

Upload a CSV with the same columns as `Telco-Customer-Churn.csv`. `customerID` and the 19 feature columns are required, and `Churn` is optional. To try it, upload the included dataset. Most of those rows were used in training, so this is a demo and not an evaluation.

The app shows a data preview, the number and share of customers flagged, each customer's churn score, a breakdown chart and a CSV download.

**Reading the scores:** the model uses balanced class weights, so the "Churn probability (%)" values run higher than real churn rates. On the test set they average about 42%, while the actual churn rate is 26.5%. Use them to rank and flag customers, not as exact probabilities.

The app does not yet validate uploads. Missing columns cause an error, unrecognised categories are scored without a warning, and unreadable `TotalCharges` values are treated as 0.

## Run the notebooks

```bash
jupyter notebook
```

Run `01_logistic_regression.ipynb` from top to bottom for the main analysis. `02_xgboost_experiment.ipynb` compares XGBoost against it and overwrites `model.joblib`.

## Workflow

1. Load the data and convert `TotalCharges` to numbers. It is stored as text because of blank values.
2. Fill the 11 missing `TotalCharges` values with 0. All of these customers have `tenure = 0`, meaning they had not been billed yet.
3. Drop `customerID` and encode the target as 0 (stayed) and 1 (churned).
4. Make a stratified 80/20 train/test split so both sets keep the same churn rate.
5. Explore the training data (churn rate by contract, internet service and tenure).
6. Build a preprocessing pipeline: median imputation and scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns. It is fitted inside each cross-validation fold, so no information leaks from validation data.
7. Compare models with 5-fold stratified cross-validation on the training set only.
8. Choose a decision threshold from out-of-fold probabilities on the training set.
9. Evaluate the final model once on the held-out test set.
10. Inspect the logistic regression coefficients.

## Model comparison

5-fold stratified cross-validation on the training data. Precision, recall and F1 are for the churn class.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.653 | 0.543 | 0.592 | 0.846 |
| Logistic Regression (`class_weight="balanced"`) | 0.517 | 0.801 | 0.628 | 0.846 |
| Random Forest (`class_weight="balanced"`) | 0.568 | 0.640 | 0.602 | 0.823 |

Balanced logistic regression has the best F1 and by far the best recall. Its ROC-AUC matches the baseline in this run (0.846). Class weights change the fitted model, but here they mainly trade precision for recall rather than improving how well customers are ranked.

## Threshold tuning

A customer is flagged as a churner when the predicted churn probability is at least the threshold. Using out-of-fold probabilities on the training set, F1 peaks at a threshold of **0.60**.

| Threshold | Precision | Recall | F1 | Share flagged |
|---|---|---|---|---|
| 0.50 | 0.517 | 0.801 | 0.628 | 41.1% |
| **0.60** | **0.572** | **0.719** | **0.637** | **33.4%** |
| 0.70 | 0.629 | 0.593 | 0.610 | 25.0% |

A lower threshold catches more churners but wastes more offers on customers who would have stayed. A higher threshold does the opposite. The right value depends on the real cost of a retention offer versus a lost customer.

## Final test-set results

The final model was trained on the full training set and evaluated once on the held-out test set (1,409 customers) at the 0.60 threshold. The model and threshold were fixed using training data only.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No churn | 0.88 | 0.78 | 0.83 | 1,035 |
| Churn | 0.54 | 0.71 | 0.61 | 374 |

ROC-AUC on the test set: **0.842**

Confusion matrix:

| | Predicted: No churn | Predicted: Churn |
|---|---|---|
| **Actual: No churn** | 810 | 225 |
| **Actual: Churn** | 110 | 264 |

## Key drivers of churn

From the training data and the logistic regression coefficients:

- **Contract type:** month-to-month customers churn far more than one- or two-year customers.
- **Internet service:** fiber-optic customers churn more than DSL or no-internet customers.
- **Tenure:** new customers are the most likely to leave, and the longer someone stays, the less likely they are to churn.

`tenure`, `MonthlyCharges` and `TotalCharges` are strongly related, so their individual coefficients should not be over-interpreted.

## XGBoost experiment

`02_xgboost_experiment.ipynb` repeats the full workflow and adds XGBoost to ask whether a gradient boosting model does better. Running it also saves the final fitted pipeline and its threshold to `model.joblib`, which the app loads.

5-fold stratified cross-validation on the training data (churn class):

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (balanced) | 0.517 | 0.801 | 0.628 | 0.846 |
| XGBoost (default settings) | 0.526 | 0.793 | 0.632 | 0.847 |
| XGBoost (tuned, 64-combination grid) | 0.518 | 0.822 | 0.635 | 0.850 |

Held-out test set, each model at its own cross-validated threshold (0.60 for both):

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (balanced) | 0.540 | 0.706 | 0.612 | 0.842 |
| XGBoost (tuned) | 0.563 | 0.727 | 0.635 | 0.848 |

**Conclusion:** the two models perform about the same. The test set has only 374 churners, so a gap of this size is within the margin of error. The final model stays balanced logistic regression because the selection rule was fixed in advance (XGBoost needed a cross-validated F1 gain of at least 0.01; it gained 0.007), and because it is simpler and easier to explain. The test set was already used once for logistic regression, so both models are reported side by side rather than choosing the winner from test results. The tuned XGBoost settings use depth-1 trees, which suggests the signal in this dataset is mostly additive.

## Limitations

- This is a public sample dataset with no observation date or defined future churn window, so the model predicts the dataset's existing `Churn` label. It should not be treated as evidence of performance on a real customer population.
- Logistic regression hyperparameters were not tuned. XGBoost was tuned with a small grid, and its best settings sit at the edge of that grid.
- The threshold is chosen to maximise F1. A real deployment should choose it from the actual cost of a retention offer versus a lost customer.

## Next steps

- Validate uploaded files in the app and show clear error messages.
- Calibrate the probabilities, or drop class weights and lower the threshold.
- Pin dependency versions in `requirements.txt`.
- Choose the threshold from real retention costs.