# Customer Churn Prediction

## Project Overview
A Machine Learning project that predicts whether a telecom customer is likely to leave a service using customer demographics, subscription details, and billing information.

The project uses the Telco Customer Churn dataset containing 7,043 customer records and 21 columns.

## Dataset
- Total Records: 7,043
- Total Columns: 21
- Target Variable: Churn
- No Churn: 5,174
- Churn: 1,869

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Project Structure
```text
customer-churn-prediction/
│## Screenshots

### Streamlit Web Application
![App Interface](screenshots/app-interface.png)

### Customer Churn Prediction Result
├── data/
│   ├── churn_data.csv
│   └── telco-customer-churn.csv
│
├── train_model.py
├── train_model_old.py
├── predict.py
├── churn_model.pkl
├── app.py
└── README.md
```

## Features
- Real-world telecom customer dataset
- Data preprocessing and missing-value handling
- Categorical feature encoding
- Feature scaling
- Machine Learning model training
- Customer churn prediction
- Churn probability estimation
- Interactive Streamlit web application

## Machine Learning Algorithm
Logistic Regression

## Model Evaluation
- Accuracy: 80.55%
- Test Records: 1,409

### Classification Report

| Metric | No Churn | Churn |
|---|---:|---:|
| Precision | 0.85 | 0.66 |
| Recall | 0.89 | 0.56 |
| F1-score | 0.87 | 0.60 |

## How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn joblib streamlit
```

### 2. Train the model
```bash
python train_model.py
```

### 3. Run prediction script
```bash
python predict.py
```

### 4. Launch Streamlit application
```bash
streamlit run app.py
```

## Important Note
The model evaluation results are based on a held-out test split of the dataset. Performance may vary on new customer data.

## Author
AI Engineer Portfolio Project
## Screenshots

### Streamlit Web Application
![App Interface](screenshots/app-interface.png)

### Customer Churn Prediction Result
![Prediction Result](screenshots/prediction-result.png)
