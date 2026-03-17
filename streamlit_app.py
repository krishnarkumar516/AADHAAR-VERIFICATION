"""
Aadhaar Fraud Detection Streamlit Application
Converts Google Colab ML model to interactive web app
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve)
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import pickle
import os

# ==================== PAGE CONFIG ====================

st.set_page_config(
    page_title="Aadhaar Verification System",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 0rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    .header-title {
        color: #1f77b4;
        font-size: 3rem;
        font-weight: bold;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 15px;
        border-radius: 5px;
    }
    .fraud-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 15px;
        border-radius: 5px;
    }
    </style>
    """, unsafe_allow_html=True)

# ==================== SESSION STATE ====================

if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'df' not in st.session_state:
    st.session_state.df = None
if 'encoders' not in st.session_state:
    st.session_state.encoders = {}

# ==================== GENERATE SAMPLE DATA ====================

@st.cache_data
def generate_sample_data(n_samples=1000):
    """Generate sample Aadhaar dataset"""
    np.random.seed(42)
    
    data = {
        'aadhaar_number': np.random.randint(100000000000, 999999999999, n_samples),
        'name': [f'Person_{i}' for i in range(n_samples)],
        'date_of_birth': pd.date_range('1950-01-01', periods=n_samples, freq='D').tolist(),
        'gender': np.random.choice(['Male', 'Female', 'Other'], n_samples),
        'state': np.random.choice(['Maharashtra', 'Tamil Nadu', 'Karnataka', 'Delhi', 'Gujarat'], n_samples),
        'city': np.random.choice(['Mumbai', 'Chennai', 'Bangalore', 'Delhi', 'Ahmedabad'], n_samples),
        'biometric_hash': [f'hash_{i:032x}' for i in range(n_samples)],
    }
    
    df = pd.DataFrame(data)
    
    # Feature engineering
    df['date_of_birth'] = pd.to_datetime(df['date_of_birth'])
    df['age'] = 2026 - df['date_of_birth'].dt.year
    df['aadhaar_length'] = df['aadhaar_number'].astype(str).apply(len)
    df['biometric_hash_length'] = df['biometric_hash'].astype(str).apply(len)
    
    # Fraud flag (same logic as your Colab)
    df['fraud_flag'] = np.where(
        (df['aadhaar_length'] != 12) |
        (df['age'] > 100) |
        (df['biometric_hash_length'] < 20) |
        (df['age'] < 1),
        1,
        0
    )
    
    return df

# ==================== TRAIN MODEL ====================

@st.cache_resource
def train_model(df):
    """Train Random Forest model"""
    
    # Prepare encoders
    le_gender = LabelEncoder()
    le_state = LabelEncoder()
    le_city = LabelEncoder()
    
    # Encode categorical features
    df_copy = df.copy()
    df_copy['gender'] = le_gender.fit_transform(df_copy['gender'])
    df_copy['state'] = le_state.fit_transform(df_copy['state'])
    df_copy['city'] = le_city.fit_transform(df_copy['city'])
    
    # Features and target
    features = ['gender', 'age', 'state', 'city', 'aadhaar_length', 'biometric_hash_length']
    X = df_copy[features]
    y = df_copy['fraud_flag']
    
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
    }
    
    return model, X_test, y_test, y_pred, y_pred_proba, metrics, features, {
        'gender': le_gender,
        'state': le_state,
        'city': le_city
    }

# ==================== VERIFY SINGLE AADHAAR ====================

def verify_single_aadhaar(model, encoders, features, data):
    """Verify single Aadhaar record"""
    
    # Create input dataframe
    input_df = pd.DataFrame([data])
    
    # Encode categorical features
    input_df['gender'] = encoders['gender'].transform(input_df['gender'])
    input_df['state'] = encoders['state'].transform(input_df['state'])
    input_df['city'] = encoders['city'].transform(input_df['city'])
    
    # Select features
    X_input = input_df[features]
    
    # Predict
    prediction = model.predict(X_input)[0]
    probability = model.predict_proba(X_input)[0][1]
    
    return prediction, probability

# ==================== MAIN APP ====================

def main():
    
    # Header
    st.markdown("<h1 class='header-title'>🔐 Aadhaar Verification System</h1>", 
                unsafe_allow_html=True)
    st.markdown("AI-Powered Fraud Detection using Machine Learning")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page:",
        ["Dashboard", "Verify Aadhaar", "Model Performance", "Data Analysis", "About"]
    )
    
    # Generate data
    if st.session_state.df is None:
        with st.spinner("Loading dataset..."):
            st.session_state.df = generate_sample_data(1000)
    
    df = st.session_state.df
    
    # Train model
    if not st.session_state.model_trained:
        with st.spinner("Training model (first time only)..."):
            (st.session_state.model, X_test, y_test, y_pred, 
             y_pred_proba, metrics, features, encoders) = train_model(df)
            st.session_state.model_trained = True
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            st.session_state.y_pred = y_pred
            st.session_state.y_pred_proba = y_pred_proba
            st.session_state.metrics = metrics
            st.session_state.features = features
            st.session_state.encoders = encoders
    
    # ==================== PAGE: DASHBOARD ====================
    
    if page == "Dashboard":
        st.subheader("📊 System Dashboard")
        
        # Metrics row
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                "Accuracy",
                f"{st.session_state.metrics['accuracy']*100:.2f}%",
                delta="High"
            )
        
        with col2:
            st.metric(
                "Precision",
                f"{st.session_state.metrics['precision']*100:.2f}%",
                delta="Good"
            )
        
        with col3:
            st.metric(
                "Recall",
                f"{st.session_state.metrics['recall']*100:.2f}%",
                delta="Good"
            )
        
        with col4:
            st.metric(
                "F1 Score",
                f"{st.session_state.metrics['f1']*100:.2f}%",
                delta="Good"
            )
        
        with col5:
            st.metric(
                "ROC AUC",
                f"{st.session_state.metrics['roc_auc']:.4f}",
                delta="Excellent"
            )
        
        st.markdown("---")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            cm = confusion_matrix(st.session_state.y_test, st.session_state.y_pred)
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Valid', 'Fraud'],
                y=['Valid', 'Fraud'],
                text=cm,
                texttemplate='%{text}',
                colorscale='Blues'
            ))
            fig.update_layout(title="Confusion Matrix", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # ROC Curve
            fpr, tpr, _ = roc_curve(st.session_state.y_test, st.session_state.y_pred_proba)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC Curve'))
            fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random Classifier'))
            fig.update_layout(title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Fraud distribution
        fraud_counts = df['fraud_flag'].value_counts()
        fig = px.pie(
            values=fraud_counts.values,
            names=['Valid', 'Fraudulent'],
            title="Fraud Distribution in Dataset",
            color_discrete_map={0: '#28a745', 1: '#dc3545'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # ==================== PAGE: VERIFY AADHAAR ====================
    
    elif page == "Verify Aadhaar":
        st.subheader("✅ Verify Single Aadhaar")
        
        st.info("Enter Aadhaar details to verify authenticity")
        
        col1, col2 = st.columns(2)
        
        with col1:
            aadhaar_num = st.number_input(
                "Aadhaar Number",
                min_value=100000000000,
                max_value=999999999999,
                value=123456789012
            )
            
            age = st.slider("Age", min_value=1, max_value=120, value=30)
            
            gender = st.selectbox(
                "Gender",
                st.session_state.encoders['gender'].classes_
            )
            
            state = st.selectbox(
                "State",
                st.session_state.encoders['state'].classes_
            )
        
        with col2:
            city = st.selectbox(
                "City",
                st.session_state.encoders['city'].classes_
            )
            
            biometric_hash = st.text_input(
                "Biometric Hash",
                value="0" * 34
            )
            
            st.write("")
            st.write("")
        
        if st.button("🔍 Verify Aadhaar", use_container_width=True):
            
            data = {
                'gender': gender,
                'age': age,
                'state': state,
                'city': city,
                'aadhaar_length': len(str(aadhaar_num)),
                'biometric_hash_length': len(biometric_hash)
            }
            
            prediction, probability = verify_single_aadhaar(
                st.session_state.model,
                st.session_state.encoders,
                st.session_state.features,
                data
            )
            
            # Display result
            st.markdown("---")
            
            if prediction == 0:
                st.markdown(
                    f"""
                    <div class='success-box'>
                    <h3>✅ VALID AADHAAR</h3>
                    <p>Fraud Probability: <strong>{probability*100:.2f}%</strong></p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class='fraud-box'>
                    <h3>⚠️ FRAUD DETECTED</h3>
                    <p>Fraud Probability: <strong>{probability*100:.2f}%</strong></p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            # Details
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Status", "🚨 FRAUD" if prediction == 1 else "✅ VALID")
            with col2:
                st.metric("Confidence", f"{max(probability, 1-probability)*100:.2f}%")
            with col3:
                st.metric("Risk Level", "HIGH" if probability > 0.7 else "LOW")
    
    # ==================== PAGE: MODEL PERFORMANCE ====================
    
    elif page == "Model Performance":
        st.subheader("📈 Model Performance Metrics")
        
        # Classification Report
        st.markdown("### Classification Report")
        report = classification_report(
            st.session_state.y_test,
            st.session_state.y_pred,
            output_dict=True,
            zero_division=0
        )
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)
        
        # Metrics Table
        st.markdown("### Key Metrics")
        metrics_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"],
            "Score": [
                f"{st.session_state.metrics['accuracy']:.4f}",
                f"{st.session_state.metrics['precision']:.4f}",
                f"{st.session_state.metrics['recall']:.4f}",
                f"{st.session_state.metrics['f1']:.4f}",
                f"{st.session_state.metrics['roc_auc']:.4f}"
            ]
        })
        st.dataframe(metrics_df, use_container_width=True)
        
        # Feature Importance
        st.markdown("### Feature Importance")
        importance = pd.Series(
            st.session_state.model.feature_importances_,
            index=st.session_state.features
        ).sort_values(ascending=True)
        
        fig = px.barh(
            x=importance.values,
            y=importance.index,
            title="Feature Importance for Fraud Detection",
            labels={"x": "Importance", "y": "Feature"}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # ==================== PAGE: DATA ANALYSIS ====================
    
    elif page == "Data Analysis":
        st.subheader("📊 Data Analysis & Visualizations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution
            fig = px.histogram(
                df,
                x="age",
                nbins=30,
                title="Age Distribution",
                color_discrete_sequence=['#1f77b4']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # State distribution
            fig = px.bar(
                df['state'].value_counts().reset_index(),
                x='index',
                y='state',
                title="Aadhaar by State",
                labels={"index": "State", "state": "Count"}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gender distribution
            fig = px.pie(
                values=df['gender'].value_counts().values,
                names=df['gender'].value_counts().index,
                title="Gender Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # City distribution
            fig = px.bar(
                df['city'].value_counts().reset_index(),
                x='index',
                y='city',
                title="Aadhaar by City",
                labels={"index": "City", "city": "Count"}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Dataset sample
        st.markdown("### Dataset Sample")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Dataset Info
        st.markdown("### Dataset Statistics")
        st.write(df[['age', 'aadhaar_length', 'biometric_hash_length']].describe())
    
    # ==================== PAGE: ABOUT ====================
    
    elif page == "About":
        st.subheader("ℹ️ About This System")
        
        st.markdown("""
        ### 🎯 Project Overview
        
        This is an **AI-powered Aadhaar Fraud Detection System** built using:
        - **Machine Learning**: Random Forest Classifier
        - **Framework**: Streamlit (Web Interface)
        - **Data Processing**: Pandas, NumPy, Scikit-learn
        - **Visualization**: Plotly, Matplotlib
        
        ### 📊 Model Details
        
        **Algorithm**: Random Forest Classifier
        - Estimators: 300
        - Max Depth: 12
        - Test Size: 20%
        
        **Features Used**:
        1. Gender (encoded)
        2. Age
        3. State (encoded)
        4. City (encoded)
        5. Aadhaar Length
        6. Biometric Hash Length
        
        ### 🎯 Fraud Detection Rules
        
        The system flags as fraudulent:
        - ❌ Invalid Aadhaar length (not 12 digits)
        - ❌ Unrealistic age (> 100 or < 1)
        - ❌ Weak biometric hash (< 20 characters)
        - ❌ Any combination of above
        
        ### 📈 Performance Metrics
        
        - **Accuracy**: {:.2f}%
        - **Precision**: {:.2f}%
        - **Recall**: {:.2f}%
        - **F1 Score**: {:.2f}%
        - **ROC AUC**: {:.4f}
        
        ### 🔒 Privacy & Security
        
        ✅ No actual Aadhaar data used
        ✅ Synthetic dataset for demonstration
        ✅ All processing on-premise
        ✅ No data transmission
        
        ### 👨‍💻 Technologies Used
        
        - Python 3.9+
        - Streamlit
        - Scikit-learn
        - Plotly
        - Pandas
        - NumPy
        
        ### 📞 Contact & Support
        
        For questions or feedback, please reach out.
        
        ---
        
        **Built with ❤️ for Fraud Detection**
        """.format(
            st.session_state.metrics['accuracy']*100,
            st.session_state.metrics['precision']*100,
            st.session_state.metrics['recall']*100,
            st.session_state.metrics['f1']*100,
            st.session_state.metrics['roc_auc']
        ))

if __name__ == "__main__":
    main()
