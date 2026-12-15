# Customer Churn Prediction

A learning project exploring customer churn with the IBM Telco Customer Churn sample dataset. The goal is to build and evaluate models that predict the `Churn` label provided in the dataset.

**Project status:** In progress. Model comparison is done on the training data; the held-out test set has not been used yet.

## Dataset

The dataset contains 7,043 customer records and 21 columns, including customer services, account details, charges, and the `Churn` target (`Yes` or `No`). About 26.5% of customers churn, so the classes are imbalanced.

Source:

- [IBM Telco Customer Churn dataset (GitHub)](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
- [Raw CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

## Project files

```text
CUSTOMER-CHURN-PREDICTION/
├── code.ipynb                # Analysis and modelling notebook
├── README.md
├── requirements.txt          # Python dependencies
└── Telco-Customer-Churn.csv  # IBM Telco churn dataset
```

## Setup and run

From the project folder, create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

Start Jupyter:

```bash
jupyter notebook
```

Open `code.ipynb` and run the cells from top to bottom.

## Workflow

1. Load and inspect the data (`info`, `describe`, missing values, duplicates, class counts).
2. Convert `TotalCharges` to numeric. It is stored as text because of blank values, which become missing.
3. Drop `customerID` and encode the target as 0 (no churn) and 1 (churn).
4. Make a stratified 80/20 train/test split so both sets keep the same churn rate.
5. Build a preprocessing pipeline: median imputation and scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns. Preprocessing is fitted inside each cross-validation fold, so no information leaks from validation data.
6. Compare models using 5-fold stratified cross-validation on the training set only.

## Model comparison

5-fold stratified cross-validation on the training data. Precision, recall and F1 are for the churn class.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.653 | 0.543 | 0.592 | 0.846 |
| Logistic Regression (`class_weight="balanced"`) | 0.516 | 0.801 | 0.628 | 0.846 |
| Random Forest (`class_weight="balanced"`) | 0.565 | 0.641 | 0.601 | 0.822 |

**Current front-runner:** balanced logistic regression. It has the best F1 and by far the best recall, catching about 80% of churners.

**Trade-off:** `class_weight="balanced"` does not improve the ranking of customers (ROC-AUC is the same as the baseline). It moves the decision threshold so more customers are flagged. Recall goes up and precision goes down, meaning roughly half of flagged customers would not actually have left. This is acceptable if a retention offer is cheap compared with losing a customer.

## Evaluation

The final model will be evaluated once on the held-out test set, reporting precision, recall, F1, ROC-AUC and a confusion matrix for customers who churn. Accuracy will be included for context but not used on its own.

**Final test-set results:** Pending.

## Next steps

- Tune the decision threshold using cross-validated probabilities.
- Tune hyperparameters with cross-validation on the training set.
- Inspect logistic regression coefficients to see which features drive churn.
- Run the final evaluation on the test set.

## Limitations

This is a learning project using a sample dataset. The dataset does not include an explicit observation date or a defined future churn window, so the model predicts the dataset's existing `Churn` label. Its results should not be treated as evidence of future performance on a real customer population.