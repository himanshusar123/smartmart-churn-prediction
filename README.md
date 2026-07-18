# SmartMart Churn Prediction - ML Engineering Pipeline

This repository contains the end-to-end Machine Learning Engineering pipeline for **SmartMart Retail Pvt. Ltd.** customer churn prediction. It is designed as the hands-on project for **Week 3 – Day 1: Machine Learning Engineering Foundations** corporate training program.

## Business Scenario
SmartMart is a retail chain in India facing a decline in marketing ROI and an increase in customer churn. The goal is to build an intelligent classifier to predict whether a customer will churn (`1`) or stay (`0`), allowing targeted retention campaigns.

---

## Directory Structure
```
smartmart-churn-prediction/
│
├── data/
│   └── smartmart_churn_data.csv    # Generated synthetic dataset
│
├── src/
│   ├── data_preprocessing.py        # Cleaning, encoding, and scaling pipeline
│   ├── model_training.py            # Training & comparing classification models
│   └── __init__.py
│
├── models/
│   ├── label_encoders.joblib       # Fit encoders for categorical columns
│   ├── scaler.joblib               # Fit StandardScaler object
│   ├── logistic_regression.joblib  # Trained Logistic Regression model
│   ├── decision_tree.joblib        # Trained Decision Tree model
│   └── best_model.joblib           # Saved best performing model
│
├── app.py                          # Streamlit Interactive Dashboard
├── generate_data.py                # Synthetic data generator script
├── requirements.txt                # Python dependencies
└── README.md                       # Documentation
```

---

## Getting Started

### 1. Setup Virtual Environment
It is recommended to run this in a python virtual environment.
```bash
python -m venv venv
venv\Scripts\activate   # On Windows
# source venv/bin/activate # On Unix/macOS
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the Dataset
Create the synthetic customer churn dataset containing duplicates, outliers, and missing values:
```bash
python generate_data.py
```

### 4. Run the Training Pipeline
Run the preprocessing and training script to clean data, train models, compare metrics, and save artifacts:
```bash
python src/model_training.py
```
*(Alternatively, you can run this directly within the Streamlit interface!)*

### 5. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## Learning Objectives Addressed
* **Problem Translation**: Mapping the business problem to a Binary Classification ML problem.
* **Exploratory Data Analysis**: Exploring features, diagnosing anomalies (outliers, missing values, duplicates).
* **Data Preprocessing**: Implementing imputation, scaling, label encoding, and robust data splits.
* **Model Training & Comparison**: Implementing Logistic Regression & Decision Tree models.
* **Model Evaluation**: Metrics breakdown (Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC).
* **Model Serialization**: Saving artifacts (`joblib`) for inference.
