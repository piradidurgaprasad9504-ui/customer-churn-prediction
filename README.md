# Customer Churn Prediction

## Project Overview
This project uses Machine Learning to predict whether a customer is likely to leave a service (churn) based on customer information.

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
│   └── churn_data.csv
│
├── train_model.py
├── predict.py
├── churn_model.pkl
├── app.py
└── README.md
```

## Features
- Customer data processing
- Machine Learning model training
- Customer churn prediction
- Interactive Streamlit web application

## Machine Learning Algorithm
Logistic Regression

## How to Run

1. Install the required libraries:
```bash
pip install pandas numpy scikit-learn joblib streamlit
```

2. Train the model:
```bash
python train_model.py
```

3. Run the prediction script:
```bash
python predict.py
```

4. Launch the web application:
```bash
streamlit run app.py
```

## Important Note
This project currently uses a small sample dataset for learning and demonstration. Its evaluation results should not be treated as evidence of real-world predictive performance.

## Author
AI Engineer Portfolio Project
## Screenshots

### Streamlit Web Application
![App Interface](screenshots/app-interface.png)

### Customer Churn Prediction Result
![Prediction Result](screenshots/prediction-result.png)
