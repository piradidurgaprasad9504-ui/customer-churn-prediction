import joblib
import pandas as pd

# Load trained model
model = joblib.load("churn_model.pkl")

# New customer details
new_customer = pd.DataFrame([{
    "gender": "Male",
    "age": 30,
    "tenure": 3,
    "monthly_charges": 85,
    "total_charges": 255,
    "contract": "Month-to-month"
}])

# Make prediction
prediction = model.predict(new_customer)

# Display result
if prediction[0] == 1:
    print("Customer may CHURN!")
else:
    print("Customer may NOT CHURN!")

print("Prediction completed successfully!")