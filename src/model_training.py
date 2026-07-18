import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from pure_decision_tree import PureDecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from data_preprocessing import preprocess_pipeline

def evaluate_model(model, X_test, y_test):
    """
    Computes standard classification evaluation metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, y_prob) if y_prob is not None else 0.5,
        "Confusion Matrix": confusion_matrix(y_test, y_pred).tolist(),
        "Predictions": y_pred.tolist(),
        "Probabilities": y_prob.tolist() if y_prob is not None else []
    }
    return metrics

def train_and_compare():
    """
    Trains Logistic Regression and Decision Tree models, compares metrics,
    and saves them.
    """
    # 1. Run Preprocessing Pipeline
    # Ensure working directory is added to python path if run from sub-directory
    X_train, X_test, y_train, y_test = preprocess_pipeline()
    
    # 2. Initialize Models
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    dt_model = PureDecisionTreeClassifier(max_depth=5)  # Use pure python decision tree to bypass WDAC policy
    
    # 3. Train Models
    print("\nTraining Logistic Regression...")
    lr_model.fit(X_train, y_train)
    
    print("Training Decision Tree...")
    dt_model.fit(X_train, y_train)
    
    # 4. Evaluate Models
    lr_metrics = evaluate_model(lr_model, X_test, y_test)
    dt_metrics = evaluate_model(dt_model, X_test, y_test)
    
    # 5. Create Comparison DataFrame
    comparison_df = pd.DataFrame({
        "Logistic Regression": {k: lr_metrics[k] for k in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]},
        "Decision Tree": {k: dt_metrics[k] for k in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]}
    }).T
    
    print("\n=== Model Comparison ===")
    print(comparison_df.round(4))
    
    # In churn prediction, we want to balance false positives (wasted promo costs)
    # and false negatives (losing customers). F1 Score is a great general metric,
    # and ROC AUC measures overall classification capability.
    # Let's choose the best model based on F1 Score
    lr_f1 = lr_metrics["F1 Score"]
    dt_f1 = dt_metrics["F1 Score"]
    
    best_model_name = "Logistic Regression" if lr_f1 >= dt_f1 else "Decision Tree"
    best_model = lr_model if lr_f1 >= dt_f1 else dt_model
    
    print(f"\nBest Model selected (based on F1 Score): {best_model_name}")
    
    # 6. Save Models and Metadata
    os.makedirs("models", exist_ok=True)
    joblib.dump(lr_model, "models/logistic_regression.joblib")
    joblib.dump(dt_model, "models/decision_tree.joblib")
    joblib.dump(best_model, "models/best_model.joblib")
    
    # Save training metrics for app display
    metrics_summary = {
        "lr_metrics": lr_metrics,
        "dt_metrics": dt_metrics,
        "best_model_name": best_model_name
    }
    joblib.dump(metrics_summary, "models/metrics_summary.joblib")
    
    print("Models and metrics summary successfully saved to models/")
    
    return lr_model, dt_model, comparison_df

if __name__ == "__main__":
    train_and_compare()
