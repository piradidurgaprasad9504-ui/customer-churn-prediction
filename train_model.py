
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = pd.read_csv("data/churn_data.csv")

# 2. Separate features and target
X = data.drop(columns=["churn", "customer_id"])
y = data["churn"].map({"No": 0, "Yes": 1})

# 3. Identify columns
numeric_features = [
    "age", "tenure", "monthly_charges", "total_charges"
]

categorical_features = ["gender", "contract"]

# 4. Preprocess data
preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 5. Create ML pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7. Train model
model.fit(X_train, y_train)

# 8. Make predictions
predictions = model.predict(X_test)

# 9. Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("MODEL TRAINING SUCCESSFUL!")
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 10. Save trained model
import joblib

joblib.dump(model, "churn_model.pkl")

print("\nModel saved successfully!")
