
import joblib
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Customer Churn Prediction")

st.title("Customer Churn Prediction")
st.write("Upload a customer CSV to estimate churn risk.")

# Load saved model
try:
    saved = joblib.load("model.joblib")
    model = saved["model"]
    threshold = saved["threshold"]
except Exception as e:
    st.error(f"Could not load the saved model: {e}")
    st.stop()

st.caption(f"Loaded {saved['name']} with threshold {threshold:.2f}")

st.info(
    f"Customers with a risk score of {threshold * 100:.0f}% "
    "or higher are flagged. This score ranks risk; it is not "
    "the exact probability of leaving."
)

uploaded_file = st.file_uploader("Upload a customer CSV", type=["csv"])

# Expected input columns
feature_columns = list(model.feature_names_in_)
required_columns = ["customerID"] + feature_columns

numeric_columns = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

allowed_categories = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
}

if uploaded_file is not None:

    try:
        customers = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Unable to read CSV file: {e}")
        st.stop()

    if customers.empty:
        st.error("The uploaded CSV contains no customer records.")
        st.stop()

    # Check required columns
    missing = [
        col for col in required_columns
        if col not in customers.columns
    ]

    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        st.stop()

    if customers["customerID"].isna().any():
        st.error("Some customerID values are missing.")
        st.stop()

    features = customers[feature_columns].copy()

    # Validate numerical columns
    for col in numeric_columns:
        if col not in features.columns:
            continue

        original = features[col]
        converted = pd.to_numeric(original, errors="coerce")

        # Blank TotalCharges is allowed only for tenure = 0
        if col == "TotalCharges":
            blank = original.astype(str).str.strip().eq("")
            zero_tenure = pd.to_numeric(
                features["tenure"], errors="coerce"
            ).eq(0)

            allowed_blank = blank & zero_tenure
            converted.loc[allowed_blank] = 0

        invalid = converted.isna()

        if invalid.any():
            st.error(
                f"Column '{col}' contains missing or invalid "
                f"numeric values in {int(invalid.sum())} row(s)."
            )
            st.stop()

        if not converted.map(lambda x: pd.notna(x) and abs(x) != float("inf")).all():
            st.error(f"Column '{col}' contains infinite values.")
            st.stop()

        features[col] = converted

    # Basic numerical range checks
    if "tenure" in features and (features["tenure"] < 0).any():
        st.error("Tenure cannot be negative.")
        st.stop()

    for col in ["MonthlyCharges", "TotalCharges"]:
        if col in features and (features[col] < 0).any():
            st.error(f"{col} cannot contain negative values.")
            st.stop()

    if "SeniorCitizen" in features:
        if not features["SeniorCitizen"].isin([0, 1]).all():
            st.error("SeniorCitizen must contain only 0 or 1.")
            st.stop()

    # Validate categorical values
    for col, allowed in allowed_categories.items():
        if col not in features.columns:
            continue

        if features[col].isna().any():
            st.error(f"Column '{col}' contains missing values.")
            st.stop()

        unexpected = set(features[col].unique()) - set(allowed)

        if unexpected:
            st.error(
                f"Unexpected values in '{col}': "
                f"{', '.join(map(str, unexpected))}"
            )
            st.stop()

    st.success("CSV validation successful!")

    # Preview
    preview_columns = [
        col for col in [
            "customerID",
            "Contract",
            "tenure",
            "InternetService",
            "MonthlyCharges",
            "TotalCharges"
        ]
        if col in customers.columns
    ]

    st.subheader("Data Preview")
    st.dataframe(customers[preview_columns].head())

    # Prediction
    try:
        risk_scores = model.predict_proba(features)[:, 1]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    predictions = (risk_scores >= threshold).astype(int)

    total = len(predictions)
    flagged = int(predictions.sum())
    share_flagged = flagged / total

    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Customers scored", f"{total:,}")
    col2.metric("Flagged as churn risk", f"{flagged:,}")
    col3.metric("Share flagged", f"{share_flagged:.1%}")

    # Results
    results = customers.copy()

    results["Churn risk score"] = (risk_scores * 100).round(1)

    results["Predicted churn"] = [
        "Yes" if prediction == 1 else "No"
        for prediction in predictions
    ]

    st.subheader("Prediction Results")
    st.dataframe(
        results[["customerID", "Churn risk score", "Predicted churn"]]
    )

    # Breakdown chart
    chart_data = pd.DataFrame({
        "Prediction": ["Churn", "No Churn"],
        "Customers": [
            int((predictions == 1).sum()),
            int((predictions == 0).sum())
        ]
    })

    st.subheader("Prediction Breakdown")
    st.bar_chart(chart_data, x="Prediction", y="Customers")

    # Download
    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Predictions",
        data=csv,
        file_name="churn_predictions.csv",
        mime="text/csv"
    )
