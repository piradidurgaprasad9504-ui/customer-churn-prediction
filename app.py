import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("churn_model.pkl")

# Page settings
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction")
st.write("Predict whether a customer may leave the service.")

st.divider()

# Customer details
st.subheader("Enter Customer Details")

gender = st.selectbox("Gender", ["Male", "Female"])

age = st.number_input(
    "Age", min_value=18, max_value=100, value=30
)

tenure = st.number_input(
    "Tenure (Months)", min_value=0, max_value=120, value=3
)

monthly_charges = st.number_input(
    "Monthly Charges", min_value=0.0, value=85.0
)

total_charges = st.number_input(
    "Total Charges", min_value=0.0, value=255.0
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

# Prediction button
if st.button("Predict Churn"):
    customer = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract": contract
    }])

    prediction = model.predict(customer)

    if prediction[0] == 1:
        st.error("Customer may CHURN!")
    else:
        st.success("Customer may NOT CHURN!")

    st.info("Prediction completed successfully.")