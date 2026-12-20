import pandas as pd

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Fill missing values with median
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Drop customer ID
df.drop("customerID", axis=1, inplace=True)

# Display results
print("Data preprocessing completed!")
print("Dataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum().sum())

# Save cleaned dataset
df.to_csv("data/cleaned_churn_data.csv", index=False)

print("\nCleaned dataset saved successfully!")