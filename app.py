import os
import sys
# Add src to path so joblib can find pure_decision_tree when loading the saved model
sys.path.append(os.path.abspath("src"))

import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

# Set Page Config
st.set_page_config(
    page_title="SmartMart Churn Predictor",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B, #FF8F8F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.4rem;
        color: #555;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border-left: 5px solid #FF4B4B;
        margin-bottom: 1rem;
    }
    .card-title {
        font-size: 0.9rem;
        color: #666;
        text-transform: uppercase;
        font-weight: bold;
    }
    .card-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #222;
    }
</style>
""", unsafe_allowed_html=True)

# Helper function to generate data and run pipeline if models don't exist
def ensure_pipeline_run():
    if not os.path.exists("data/smartmart_churn_data.csv"):
        from generate_data import generate_synthetic_data
        st.info("Generating synthetic dataset...")
        df = generate_synthetic_data()
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/smartmart_churn_data.csv", index=False)
        
    if not os.path.exists("models/best_model.joblib") or not os.path.exists("models/metrics_summary.joblib"):
        st.info("Training baseline models...")
        import sys
        sys.path.append(os.path.abspath("src"))
        from model_training import train_and_compare
        train_and_compare()

# Navigation Sidebar
st.sidebar.image("https://img.icons8.com/clouds/200/shopping-cart.png", width=120)
st.sidebar.title("SmartMart ML Platform")
app_mode = st.sidebar.radio(
    "Go To Page",
    ["Overview & Business Case", "Exploratory Data Analysis", "Model Pipeline & Training", "Real-Time Prediction"]
)

# Load data helper
@st.cache_data
def load_raw_data():
    if os.path.exists("data/smartmart_churn_data.csv"):
        return pd.read_csv("data/smartmart_churn_data.csv")
    return None

# Ensure models and data are ready
ensure_pipeline_run()
df_raw = load_raw_data()

# ----------------- PAGE 1: OVERVIEW & BUSINESS CASE -----------------
if app_mode == "Overview & Business Case":
    st.markdown('<div class="main-header">SmartMart Customer Churn Engine</div>', unsafe_allowed_html=True)
    st.markdown('<div class="sub-header">Week 3 – Day 1: Machine Learning Engineering Foundations</div>', unsafe_allowed_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Business Scenario: SmartMart Retail Pvt. Ltd.")
        st.write("""
        SmartMart is one of India's fastest-growing retail chains with over **12 million registered customers** and **500+ stores**. 
        
        The marketing department spends crores every year on promotional campaigns. However, customer churn is increasing, discount coupons are sent to inactive users while loyal customers are sometimes ignored, resulting in a continuously declining marketing Return on Investment (ROI).
        
        ### The Goal
        To build an intelligent Machine Learning system that predicts whether a customer is likely to leave (churn) or stay. This allows the marketing team to target at-risk customers proactively with personalized offers.
        """)
        
        st.info("""
        💡 **ML Engine Objective**: Classify customers into **Churn (1)** or **Retained (0)** using demographics and transaction behaviors.
        """)
        
        st.subheader("Machine Learning Engineering Lifecycle")
        st.write("""
        Unlike core data science, ML Engineering focuses on building reliable, repeatable, and production-ready pipelines.
        """)
        
        # Draw a beautiful flow diagram using mermaid or layout
        st.markdown("""
        ```
        [Business Requirement] ➔ [Data Extraction] ➔ [Data Cleaning & EDA] ➔ [Feature Engineering] ➔ [Model Training] ➔ [Model Evaluation] ➔ [Model Versioning & Saving] ➔ [Deployment]
        ```
        """)
        
    with col2:
        st.subheader("Platform Stats")
        st.markdown("""
        <div class="metric-card">
            <div class="card-title">Registered Customers</div>
            <div class="card-value">12.4 Million</div>
        </div>
        <div class="metric-card" style="border-left: 5px solid #FFC107;">
            <div class="card-title">Retail Stores</div>
            <div class="card-value">500+ across India</div>
        </div>
        <div class="metric-card" style="border-left: 5px solid #28A745;">
            <div class="card-title">Target Variable</div>
            <div class="card-value">Churn (Binary)</div>
        </div>
        """, unsafe_allowed_html=True)

# ----------------- PAGE 2: EXPLORATORY DATA ANALYSIS -----------------
elif app_mode == "Exploratory Data Analysis":
    st.markdown('<div class="main-header">Exploratory Data Analysis</div>', unsafe_allowed_html=True)
    st.markdown('<div class="sub-header">Understand and diagnose anomalies in SmartMart Customer Data</div>', unsafe_allowed_html=True)
    
    if df_raw is not None:
        # Show stats row
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Raw Dataset Size", f"{df_raw.shape[0]} rows")
        col2.metric("Features", f"{df_raw.shape[1] - 1} features")
        col3.metric("Duplicate Rows", f"{df_raw.duplicated().sum()}")
        col4.metric("Missing Values Total", f"{df_raw.isnull().sum().sum()}")
        
        st.write("### Raw Dataset Sample")
        st.dataframe(df_raw.head(10))
        
        st.write("### Data Quality Diagnostics")
        col_missing, col_outliers = st.columns(2)
        
        with col_missing:
            st.write("#### Missing Values per Column")
            missing_df = df_raw.isnull().sum().reset_index()
            missing_df.columns = ["Feature", "Missing Count"]
            fig_missing = px.bar(
                missing_df[missing_df["Missing Count"] > 0],
                x="Feature", y="Missing Count",
                color="Missing Count",
                color_continuous_scale="Reds",
                title="Features with Missing Values"
            )
            st.plotly_chart(fig_missing, use_container_width=True)
            
        with col_outliers:
            st.write("#### Outlier Profiling (Income & Age)")
            st.write("The dataset contains intentional anomalies to teach students preprocessing:")
            st.write(f"- Minimum Age: **{df_raw['Age'].min()}** (Negative Age outlier!)")
            st.write(f"- Maximum Age: **{df_raw['Age'].max()}** (Extreme Age outlier!)")
            st.write(f"- Maximum Income: **₹{df_raw['Income'].max():,.2f}** (High Income outlier!)")
            st.write(f"- Maximum Discount Usage: **{df_raw['Discount Usage'].max():.2f}** (Greater than 100%!)")
            
        st.write("### Visualizing Feature Relationships")
        col_p1, col_p2 = st.columns(2)
        
        with col_p1:
            # Churn vs Tenure Boxplot
            fig_tenure = px.box(
                df_raw, x="Churn", y="Tenure", 
                color="Churn", 
                title="Tenure (Months) distribution by Churn Status",
                color_discrete_map={0: "#28A745", 1: "#FF4B4B"}
            )
            st.plotly_chart(fig_tenure, use_container_width=True)
            
        with col_p2:
            # Orders vs Discount Usage Scatterplot
            # drop nans for plotting
            plot_df = df_raw.dropna(subset=["Orders", "Discount Usage", "Churn"])
            fig_scatter = px.scatter(
                plot_df, x="Orders", y="Discount Usage", 
                color=plot_df["Churn"].astype(str),
                title="Orders vs Discount Usage (Colored by Churn)",
                color_discrete_map={"0": "#28A745", "1": "#FF4B4B"}
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

# ----------------- PAGE 3: MODEL PIPELINE & TRAINING -----------------
elif app_mode == "Model Pipeline & Training":
    st.markdown('<div class="main-header">Model Pipeline & Evaluation</div>', unsafe_allowed_html=True)
    st.markdown('<div class="sub-header">Train, Evaluate, and Compare Logistic Regression & Decision Tree models</div>', unsafe_allowed_html=True)
    
    # Load comparison metrics
    if os.path.exists("models/metrics_summary.joblib"):
        summary = joblib.load("models/metrics_summary.joblib")
        lr_metrics = summary["lr_metrics"]
        dt_metrics = summary["dt_metrics"]
        best_model_name = summary["best_model_name"]
        
        # Display comparison table
        st.subheader("Model Comparison Summary")
        comparison_data = {
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"],
            "Logistic Regression": [
                lr_metrics["Accuracy"], lr_metrics["Precision"], lr_metrics["Recall"], lr_metrics["F1 Score"], lr_metrics["ROC AUC"]
            ],
            "Decision Tree": [
                dt_metrics["Accuracy"], dt_metrics["Precision"], dt_metrics["Recall"], dt_metrics["F1 Score"], dt_metrics["ROC AUC"]
            ]
        }
        comp_df = pd.DataFrame(comparison_data)
        st.dataframe(comp_df.style.highlight_max(subset=["Logistic Regression", "Decision Tree"], color="#FFE2E2", axis=1))
        
        st.success(f"🏆 **Best Model Selected**: **{best_model_name}** (based on higher F1 Score)")
        
        # Metrics Charts
        st.write("### Metric Comparison Visualizer")
        melted_df = pd.melt(comp_df, id_vars=["Metric"], value_vars=["Logistic Regression", "Decision Tree"], var_name="Model", value_name="Value")
        fig_metrics = px.bar(
            melted_df, x="Metric", y="Value", color="Model",
            barmode="group", color_discrete_sequence=["#FF4B4B", "#28A745"],
            title="Accuracy vs. Precision vs. Recall vs. F1 vs. ROC AUC"
        )
        st.plotly_chart(fig_metrics, use_container_width=True)
        
        # Confusion Matrices
        st.write("### Confusion Matrices")
        col_cm1, col_cm2 = st.columns(2)
        
        with col_cm1:
            st.write("#### Logistic Regression")
            cm_lr = np.array(lr_metrics["Confusion Matrix"])
            # Format confusion matrix plot
            fig_cm_lr = px.imshow(
                cm_lr, text_auto=True, 
                labels=dict(x="Predicted", y="Actual"),
                x=["Stay (0)", "Leave (1)"],
                y=["Stay (0)", "Leave (1)"],
                color_continuous_scale="Blues",
                title="LR Confusion Matrix"
            )
            st.plotly_chart(fig_cm_lr, use_container_width=True)
            
        with col_cm2:
            st.write("#### Decision Tree")
            cm_dt = np.array(dt_metrics["Confusion Matrix"])
            fig_cm_dt = px.imshow(
                cm_dt, text_auto=True,
                labels=dict(x="Predicted", y="Actual"),
                x=["Stay (0)", "Leave (1)"],
                y=["Stay (0)", "Leave (1)"],
                color_continuous_scale="Greens",
                title="DT Confusion Matrix"
            )
            st.plotly_chart(fig_cm_dt, use_container_width=True)
            
        # Re-train Pipeline trigger
        st.subheader("Pipeline Automation")
        st.write("Triggering the pipeline will clean raw data, generate new splits, re-train models, and save them.")
        if st.button("Re-run Training Pipeline"):
            with st.spinner("Executing pipeline..."):
                import sys
                sys.path.append(os.path.abspath("src"))
                from model_training import train_and_compare
                train_and_compare()
                st.success("Pipeline executed and models saved successfully!")
                st.experimental_rerun()
                
    else:
        st.warning("Models not trained yet. Please click the button below to train models.")
        if st.button("Train Models Now"):
            with st.spinner("Training..."):
                import sys
                sys.path.append(os.path.abspath("src"))
                from model_training import train_and_compare
                train_and_compare()
                st.experimental_rerun()

# ----------------- PAGE 4: REAL-TIME PREDICTION -----------------
elif app_mode == "Real-Time Prediction":
    st.markdown('<div class="main-header">Real-Time Churn Predictor</div>', unsafe_allowed_html=True)
    st.markdown('<div class="sub-header">Enter details of a customer to compute their Churn risk</div>', unsafe_allowed_html=True)
    
    # Check if models are loaded
    if os.path.exists("models/best_model.joblib") and os.path.exists("models/label_encoders.joblib"):
        # Load Preprocessors
        encoders = joblib.load("models/label_encoders.joblib")
        scaler = joblib.load("models/scaler.joblib")
        feature_names = joblib.load("models/feature_names.joblib")
        
        # Load models
        lr_model = joblib.load("models/logistic_regression.joblib")
        dt_model = joblib.load("models/decision_tree.joblib")
        best_model = joblib.load("models/best_model.joblib")
        summary = joblib.load("models/metrics_summary.joblib")
        best_name = summary["best_model_name"]
        
        # Design Layout Form
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Customer Characteristics")
            
            # Interactive fields
            age = st.slider("Age", min_value=18, max_value=85, value=35)
            gender = st.selectbox("Gender", options=["Male", "Female", "Other"])
            income = st.slider("Monthly Income (INR)", min_value=10000, max_value=300000, value=50000, step=5000)
            location = st.selectbox("Location", options=["North", "South", "East", "West", "Central"])
            membership = st.selectbox("Membership Tier", options=["Silver", "Gold", "Platinum"])
            tenure = st.slider("Tenure (Months active)", min_value=1, max_value=72, value=18)
            orders = st.slider("Total Orders", min_value=1, max_value=120, value=25)
            discount_usage = st.slider("Discount Usage Rate", min_value=0.0, max_value=1.0, value=0.15, step=0.05)
            
            selected_model_name = st.selectbox("Select Model for Prediction", options=[f"Best Model ({best_name})", "Logistic Regression", "Decision Tree"])
            
            # Resolve model to use
            if "Best Model" in selected_model_name:
                model_to_use = best_model
                actual_name = best_name
            elif selected_model_name == "Logistic Regression":
                model_to_use = lr_model
                actual_name = "Logistic Regression"
            else:
                model_to_use = dt_model
                actual_name = "Decision Tree"
                
        with col2:
            st.subheader("Engine Prediction Result")
            st.write("Press the Predict button to process the customer attributes through the ML pipeline.")
            
            if st.button("Predict Churn Risk", type="primary"):
                # 1. Construct input DataFrame
                input_df = pd.DataFrame([{
                    "Age": float(age),
                    "Gender": gender,
                    "Income": float(income),
                    "Location": location,
                    "Orders": float(orders),
                    "Membership": membership,
                    "Tenure": float(tenure),
                    "Discount Usage": float(discount_usage)
                }])
                
                # 2. Preprocess Categorical features using loaded Label Encoders
                # We need to map exactly the same transformations
                for col in ["Gender", "Location", "Membership"]:
                    le = encoders[col]
                    input_df[col] = le.transform(input_df[col].astype(str))
                    
                # 3. Order columns correctly (must match training feature order)
                input_df = input_df[feature_names]
                
                # 4. Scale inputs using standard scaler
                input_scaled = scaler.transform(input_df)
                input_scaled_df = pd.DataFrame(input_scaled, columns=feature_names)
                
                # 5. Predict
                prediction = model_to_use.predict(input_scaled_df)[0]
                probability = model_to_use.predict_proba(input_scaled_df)[0][1]
                
                # Display results
                st.write(f"**Model Used**: {actual_name}")
                
                # Visual probability gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = probability * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Churn Probability (%)", 'font': {'size': 18}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "#FF4B4B" if probability > 0.5 else "#28A745"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 35], 'color': '#d4edda'},
                            {'range': [35, 70], 'color': '#fff3cd'},
                            {'range': [70, 100], 'color': '#f8d7da'}
                        ],
                    }
                ))
                fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                if prediction == 1:
                    st.error("🚨 **High Churn Risk!** This customer is highly likely to leave SmartMart.")
                    
                    # Custom Recommendation based on inputs
                    st.write("### Recommended Retention Strategy:")
                    recommendations = []
                    if membership == "Silver":
                        recommendations.append("- **Membership Upgrade**: Offer a free 1-month Gold membership trial to increase customer lock-in.")
                    if discount_usage < 0.2:
                        recommendations.append("- **Targeted Incentive**: Send a high-value discount voucher (e.g. 20% off on their next purchase).")
                    if orders < 15:
                        recommendations.append("- **Re-engagement Campaign**: Send a personalized email highlight of top products matching their category preferences.")
                    if tenure < 12:
                        recommendations.append("- **New Customer Support**: Schedule a feedback call to check if they faced any issues in their onboarding phase.")
                    
                    if not recommendations:
                        recommendations.append("- **General Retention Offer**: Offer a direct discount on their next transaction and assign a dedicated relationship manager.")
                        
                    for rec in recommendations:
                        st.write(rec)
                else:
                    st.success("✅ **Low Churn Risk.** This customer is likely to stay loyal to SmartMart.")
                    st.write("### Customer Relationship Management:")
                    st.write("- **Loyalty Reward**: Send a 'Thank You' email with early access to upcoming sales.")
                    st.write("- **Upsell Opportunity**: Introduce them to premium subscription plans/benefits.")
    else:
        st.error("Model artifacts not loaded. Please go to the 'Model Pipeline & Training' page and train models first.")
