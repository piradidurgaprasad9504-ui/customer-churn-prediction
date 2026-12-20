
import joblib
import pandas as pd

# Load trained model
model = joblib.load("churn_model.pkl")

# New customer details
new_customer = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 255.0
}])

# Make prediction
prediction = model.predict(new_customer)
probability = model.predict_proba(new_customer)[0][1]

# Display result
if prediction[0] == 1:
    print("Customer may CHURN!")
else:
    print("Customer may NOT CHURN!")

print("Churn probability:", round(probability * 100, 2), "%")
print("Prediction completed successfully!")
