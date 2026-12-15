# Customer Churn Prediction

A learning project exploring customer churn with the IBM Telco Customer Churn sample dataset. The goal is to build and evaluate a baseline model that predicts the `Churn` label provided in the dataset.

**Project status:** In progress

## Dataset

The dataset contains 7,043 customer records and 21 columns, including customer services, account details, charges, and the `Churn` target (`Yes` or `No`).

- [View the dataset on IBM’s GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
- [Download the CSV directly](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

The CSV is not included in this repository. Download it and place it in the project root beside `code.ipynb`. Keep the filename as `Telco-Customer-Churn.csv`.

## Project files

```text
CUSTOMER-CHURN-PREDICTION/
├── code.ipynb
├── README.md
└── Telco-Customer-Churn.csv  # Download separately; not tracked in this repository
```

## Setup and run

From the project folder, create and activate a virtual environment, then install the notebook dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn notebook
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

## Current workflow

The notebook currently covers:

- Loading and inspecting the data
- Converting `TotalCharges` to a numeric type
- Checking missing values, duplicate rows, and the churn label counts
- Building a preprocessing pipeline and a logistic regression baseline

The next steps are to use a stratified train/test split, compare models with cross-validation on the training data, and evaluate the selected model on the held-out test set at the end.

## Evaluation

The final evaluation will report metrics for customers who churn, including precision, recall, F1-score, and a confusion matrix. Accuracy will be included for context, but will not be used on its own.

**Final test-set results:** Pending.

## Limitations

This is a learning project using a sample dataset. The dataset does not include an explicit observation date or a defined future churn window, so the model predicts the dataset’s existing `Churn` label. Its results should not be treated as evidence of future performance on a real customer population.