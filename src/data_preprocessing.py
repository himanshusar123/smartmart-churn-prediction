import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def clean_data(df):
    """
    Cleans duplicates, handles missing values, and fixes outliers in the dataset.
    """
    df_clean = df.copy()
    
    # 1. Handle Duplicate Records
    duplicates_count = df_clean.duplicated().sum()
    if duplicates_count > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"Dropped {duplicates_count} duplicate records.")
    
    # 2. Handle Outliers/Invalid values
    # Age: replace negative and > 100 values with median age
    median_age = df_clean[(df_clean['Age'] >= 18) & (df_clean['Age'] <= 100)]['Age'].median()
    if pd.isna(median_age):
        median_age = 35.0
    df_clean.loc[(df_clean['Age'] < 18) | (df_clean['Age'] > 100), 'Age'] = median_age
    
    # Income: replace very high outliers (> 500,000) with median income
    median_income = df_clean[df_clean['Income'] <= 500000]['Income'].median()
    if pd.isna(median_income):
        median_income = 75000.0
    df_clean.loc[df_clean['Income'] > 500000, 'Income'] = median_income
    
    # Discount Usage: clamp values between 0.0 and 1.0
    df_clean.loc[df_clean['Discount Usage'] < 0.0, 'Discount Usage'] = 0.0
    df_clean.loc[df_clean['Discount Usage'] > 1.0, 'Discount Usage'] = 1.0
    
    # 3. Handle Missing Values
    # Numerical columns: fill with median
    num_cols_with_nan = ['Age', 'Income', 'Orders', 'Discount Usage', 'Tenure']
    for col in num_cols_with_nan:
        if col in df_clean.columns:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            
    # Categorical columns: fill with mode
    cat_cols_with_nan = ['Gender', 'Location', 'Membership']
    for col in cat_cols_with_nan:
        if col in df_clean.columns:
            mode_val = df_clean[col].mode()[0]
            df_clean[col] = df_clean[col].fillna(mode_val)
            
    return df_clean

def preprocess_pipeline(data_path="data/smartmart_churn_data.csv", save_artifacts=True):
    """
    Runs the full preprocessing pipeline: loading, cleaning, encoding, splitting, and scaling.
    Saves fit preprocessors for future inference.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run generate_data.py first.")
        
    df = pd.read_csv(data_path)
    print(f"Loaded raw dataset of shape {df.shape}")
    
    # Clean data
    df_clean = clean_data(df)
    
    # Drop identifier column
    if 'Customer ID' in df_clean.columns:
        df_clean = df_clean.drop(columns=['Customer ID'])
        
    # Fit & save encoders for categorical variables
    categorical_cols = ['Gender', 'Location', 'Membership']
    encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_clean[col] = le.fit_transform(df_clean[col].astype(str))
        encoders[col] = le
        
    # Split features and target
    X = df_clean.drop(columns=['Churn'])
    y = df_clean['Churn']
    
    # Train-test split (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale numerical features
    scaler = StandardScaler()
    
    # Features to scale: Age, Income, Orders, Tenure, Discount Usage
    # Since all features are now numerical (after label encoding), we can scale them all or select original numerical ones
    # Let's scale all features for simpler pipeline or scale specific ones.
    # Scaler on all features makes it easy to save and apply.
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame to preserve feature names (useful for feature importances)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    # Save artifacts
    if save_artifacts:
        os.makedirs("models", exist_ok=True)
        joblib.dump(encoders, "models/label_encoders.joblib")
        joblib.dump(scaler, "models/scaler.joblib")
        joblib.dump(X_train.columns.tolist(), "models/feature_names.joblib")
        print("Preprocessors and feature names saved to models/")
        
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preprocess_pipeline()
    print("Preprocessing completed successfully.")
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    print(f"Train Churn ratio: {y_train.mean():.2%}")
