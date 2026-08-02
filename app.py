"""
Customer Churn Prediction Streamlit Application.
"""

import streamlit as st
import pandas as pd

from src.predict import predict


# -------------------- Page Configuration -------------------- #

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered",
)

# -------------------- Header -------------------- #

st.title("📊 Customer Churn Prediction")
st.markdown(
    """
Predict whether a telecom customer is likely to churn using a
Machine Learning model trained on the Telco Customer Churn Dataset.
"""
)

st.divider()

# -------------------- Customer Information -------------------- #

st.subheader("Customer Information")

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

senior = st.selectbox(
    "Senior Citizen",
    [0, 1]
)

partner = st.selectbox(
    "Partner",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Dependents",
    ["Yes", "No"]
)

tenure = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=100,
    value=12
)

phone = st.selectbox(
    "Phone Service",
    ["Yes", "No"]
)

multiple = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

online_backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

device = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

tech = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.35,
    format="%.2f"
)

total = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=844.20,
    format="%.2f"
)

st.divider()

if st.button("Predict Churn", use_container_width=True):

    input_df = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone],
        "MultipleLines": [multiple],
        "InternetService": [internet],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device],
        "TechSupport": [tech],
        "StreamingTV": [tv],
        "StreamingMovies": [movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless],
        "PaymentMethod": [payment],
        "MonthlyCharges": [monthly],
        "TotalCharges": [total],
    })

    try:

        prediction, probability = predict(input_df)

        churn_probability = probability[0][1]

        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.error("⚠️ Customer is likely to churn.")
        else:
            st.success("✅ Customer is not likely to churn.")

        st.metric(
            label="Churn Probability",
            value=f"{churn_probability:.2%}"
        )

    except Exception as e:
        st.exception(e)

st.divider()

st.caption(
    "Built with Streamlit • Scikit-learn • Random Forest Classifier"
)