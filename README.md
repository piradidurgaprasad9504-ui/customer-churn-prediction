
# Customer Churn Prediction

## Live Demo
[Launch Live App](https://customer-churn-prediction-6kkwk9h9ueqnqxjbjyntmh.streamlit.app/)
## Screenshots

### 1. Streamlit Web Application

![App Interface](screenshots/app-interface.png)

### 2. Customer Details

![Customer Details](screenshots/customer-details.png)

### 3. Prediction Result

![Prediction Result](screenshots/prediction-result.png)


## Project Overview

## Project Overview
A Machine Learning project that predicts whether a telecom customer is likely to leave a service using customer demographics, subscription details, and billing information.

The project uses the Telco Customer Churn dataset containing 7,043 customer records.

## Dataset
- Records: 7,043
- Columns: 21
- Target: Churn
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
│
├── data/
│   ├── churn_data.csv
│   ├── cleaned_churn_data.csv
│   └── Telco-Customer-Churn.csv
│
├── screenshots/
│   ├── app-interface.png
│   ├── customer-details.png
│   └── prediction-result.png
│
├── train_model.py
├── train_model_old.py
├── predict.py
├── churn_model.pkl
├── app.py
├── .gitignore
└── README.md
```

## Features
- Real-world telecom customer dataset
- Data preprocessing and missing-value handling
- Categorical feature encoding
- Feature scaling
- Logistic Regression model
- Customer churn prediction
- Churn probability estimation
- Interactive Streamlit application

## Model Evaluation

- Algorithm: Logistic Regression
- Accuracy: 80.55%
- Test Records: 1,409
- Churn Precision: 0.66
- Churn Recall: 0.56
- Churn F1-score: 0.60

Accuracy alone does not fully represent model performance. The dataset contains more non-churn customers than churn customers, so churn recall is also important.

## How to Run

Install dependencies:

```bash
pip install pandas numpy scikit-learn joblib streamlit
```

Train the model:

```bash
python train_model.py
```

Run prediction:

```bash
python predict.py
```

Launch the web application:

```bash
streamlit run app.py
```

## Future Improvements
- Improve churn recall using class weights.
- Experiment with Random Forest and XGBoost.
- Tune model hyperparameters.

## Author
AI Engineer Portfolio Project
