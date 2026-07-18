import os
import numpy as np
import pandas as pd

def generate_synthetic_data(num_records=2000, seed=42):
    np.random.seed(seed)
    
    # Generate Customer IDs
    customer_ids = [f"SM{10000 + i}" for i in range(num_records)]
    
    # Generate Age (18 to 75)
    age = np.random.randint(18, 76, size=num_records).astype(float)
    
    # Generate Gender (Male, Female, Other)
    gender_choices = ["Male", "Female", "Other"]
    gender = np.random.choice(gender_choices, size=num_records, p=[0.48, 0.48, 0.04])
    
    # Generate Income (20,000 to 180,000 INR per month)
    income = np.random.randint(20000, 180001, size=num_records).astype(float)
    
    # Generate Location (Region-based for India/enterprise)
    locations = ["North", "South", "East", "West", "Central"]
    location = np.random.choice(locations, size=num_records)
    
    # Generate Membership type
    memberships = ["Silver", "Gold", "Platinum"]
    membership = np.random.choice(memberships, size=num_records, p=[0.50, 0.35, 0.15])
    
    # Generate Tenure in months (1 to 60)
    tenure = np.random.randint(1, 61, size=num_records).astype(float)
    
    # Generate Orders (1 to 100)
    orders = np.random.randint(1, 101, size=num_records).astype(float)
    
    # Generate Discount Usage (0.0 to 1.0)
    discount_usage = np.random.beta(a=2, b=5, size=num_records)  # skewed towards lower usage
    
    # Create target variable 'Churn' based on logical relationships to make ML models learnable
    # Base probability of churn is 20%
    churn_prob = 0.20
    
    # Adjust probability based on features
    # 1. New customers (low tenure) are more likely to churn
    churn_prob += np.where(tenure < 12, 0.25, 0.0)
    churn_prob -= np.where(tenure > 36, 0.15, 0.0)
    
    # 2. Customers with low order frequency are more likely to churn
    churn_prob += np.where(orders < 10, 0.20, 0.0)
    churn_prob -= np.where(orders > 40, 0.10, 0.0)
    
    # 3. Premium membership tiers churn less
    churn_prob += np.where(membership == "Silver", 0.10, 0.0)
    churn_prob -= np.where(membership == "Platinum", 0.15, 0.0)
    
    # 4. Age factor (younger customers churn slightly more)
    churn_prob += np.where(age < 30, 0.10, 0.0)
    
    # Clip probabilities between 5% and 95%
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    
    # Generate Churn based on probability
    churn = np.random.binomial(n=1, p=churn_prob)
    
    # Build initial dataframe
    df = pd.DataFrame({
        "Customer ID": customer_ids,
        "Age": age,
        "Gender": gender,
        "Income": income,
        "Location": location,
        "Orders": orders,
        "Membership": membership,
        "Tenure": tenure,
        "Discount Usage": discount_usage,
        "Churn": churn
    })
    
    # Introduce anomalies for cleaning demonstrations:
    # 1. Missing Values (~5% in Age, Income, Gender, Orders, Discount Usage)
    for col in ["Age", "Income", "Gender", "Orders", "Discount Usage"]:
        mask = np.random.random(num_records) < 0.05
        df.loc[mask, col] = np.nan
        
    # 2. Outliers
    # Very high income outliers (e.g. 1,500,000 INR)
    income_outliers_idx = np.random.choice(num_records, size=5, replace=False)
    df.loc[income_outliers_idx, "Income"] = 1500000.0
    
    # Negative age outliers and ultra-high age outliers
    age_outliers_idx = np.random.choice(num_records, size=3, replace=False)
    df.loc[age_outliers_idx[0], "Age"] = -5.0
    df.loc[age_outliers_idx[1:], "Age"] = 150.0
    
    # Invalid discount usage values (greater than 1)
    discount_outliers_idx = np.random.choice(num_records, size=4, replace=False)
    df.loc[discount_outliers_idx, "Discount Usage"] = 2.5
    
    # 3. Duplicate Records
    duplicates = df.sample(n=20, random_state=42)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # Shuffle dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    print("Generating synthetic customer churn dataset for SmartMart...")
    df = generate_synthetic_data()
    
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    
    output_path = os.path.join("data", "smartmart_churn_data.csv")
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created and saved to {output_path}")
    print(f"Dataset shape: {df.shape}")
    print(f"Churn value counts:\n{df['Churn'].value_counts(dropna=False)}")
    print(f"Missing values counts:\n{df.isnull().sum()}")
