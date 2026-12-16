import joblib
import streamlit as st
import pandas as pd

st.set_page_config("CUSTOMER-CHURN-PREDICTION")
st.write("Upload a customer CSV to estimate churn risk")


saved=joblib.load("model.joblib")
model=saved["model"]
threshold=saved["threshold"]

st.caption(f"Loaded {saved['name']} with threshold {threshold:.2f}")
st.info(
    f"Customers with a risk score of {threshold * 100:.0f} or higher (out of 100) are flagged. "
    "The score ranks risk; it is not the exact chance of leaving."
)

uploaded_file=st.file_uploader("Upload a csv file",type=["csv"])
if uploaded_file:
    preview_columns=["customerID",
            "Contract",
            "tenure",
            "InternetService",
            "MonthlyCharges",
            "TotalCharges"
        ]
    customers=pd.read_csv(uploaded_file)
    required = ["customerID"] + list(model.feature_names_in_)
    missing = [col for col in required if col not in customers.columns]
    if missing:
        st.error(f"Your file is missing these columns: {', '.join(missing)}")
        st.stop()

        
    st.title("Data Preview")
    st.dataframe(customers[preview_columns].head())

    features=customers.drop(columns=["customerID","Churn"],errors="ignore")
    features["TotalCharges"] = pd.to_numeric(
        features["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    ).fillna(0)
    Churn_risk_score = model.predict_proba(features)[:, 1]
    predictions = (Churn_risk_score>= threshold).astype(int)

    
    total = len(predictions)
    flagged = int(predictions.sum())
    share_flagged = flagged / total if total else 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Customers scored", f"{total:,}")
    col2.metric("Flagged as churn risk", f"{flagged:,}")
    col3.metric("Share flagged", f"{share_flagged:.1%}")

    display_columns=["customerID","Churn risk score","Predicted churn"]
    results=customers.copy()
    results["Churn risk score"] = (Churn_risk_score * 100).round(1)
    results["Predicted churn"] = [
        "Yes" if prediction == 1 else "No"
        for prediction in predictions    ]
    st.subheader("Prediction Results")
    st.dataframe(results[display_columns])

    chart_data=pd.DataFrame(
        {"Prediction":["Churn","No Churn"],
         "Customers":[int((predictions==1).sum()),int((predictions==0).sum())]
                      }
    )
    st.subheader("Prediction Breakdown")
    st.bar_chart(chart_data,x="Prediction",y="Customers")




    csv=results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Prediction",
        data=csv,
        file_name="churn_predictions.csv",
        mime="text/csv")
    
    
    