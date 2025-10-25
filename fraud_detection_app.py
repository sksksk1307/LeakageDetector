import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
import joblib
from credit_card_fraud_example import load_and_preprocess_data
from adversarial_validator import AdversarialValidator

# Set page configuration
st.set_page_config(page_title="Credit Card Fraud Detection Analysis", layout="wide")

# Add custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stPlotlyChart {
        width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the preprocessed data"""
    return load_and_preprocess_data('credit_card_transactions.csv')

def get_unique_categories(df):
    """Get unique categories from the dataset"""
    return sorted(df['category'].unique().tolist())

def get_unique_merchants(df):
    """Get unique merchants from the dataset"""
    return sorted(df['merchant'].unique().tolist()[:5])  # Limiting to 5 merchants for simplicity

def plot_confusion_matrix(y_true, y_pred):
    """Create confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred)
    fig = plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    return fig

def plot_feature_importance(model, feature_names):
    """Create feature importance plot"""
    importances = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    fig = px.bar(importances, x='importance', y='feature', 
                 title='Feature Importance',
                 orientation='h')
    fig.update_layout(height=600)
    return fig

def plot_correlation_heatmap(data):
    """Create correlation heatmap"""
    corr = data.corr()
    fig = px.imshow(corr, 
                    title='Feature Correlation Heatmap',
                    color_continuous_scale='RdBu')
    return fig

def encode_categorical(value, mapping):
    """Encode categorical value using the mapping"""
    return mapping.get(value, 0)

def calculate_distance(lat1, long1, lat2, long2):
    """Calculate distance between two points"""
    return np.sqrt((lat1 - lat2)**2 + (long1 - long2)**2)

def is_night_hour(hour):
    """Check if hour is during night time (10 PM - 5 AM)"""
    return 1 if (hour >= 22 or hour <= 5) else 0

def is_weekend(day):
    """Check if day is weekend"""
    return 1 if day in [5, 6] else 0

def main():
    st.title("Credit Card Fraud Detection Analysis")
    
    try:
        # Load data
        with st.spinner("Loading data..."):
            train_data, test_data = load_data()
            
            # Store the raw data in session state for category/merchant encoding
            if 'raw_data' not in st.session_state:
                df = pd.read_csv('credit_card_transactions.csv')
                st.session_state.raw_data = df
                st.session_state.category_mapping = {cat: idx for idx, cat in enumerate(df['category'].unique())}
                st.session_state.merchant_mapping = {merchant: idx for idx, merchant in enumerate(df['merchant'].unique())}
            
            # Train model at startup if not already trained
            if 'model' not in st.session_state:
                with st.spinner("Training model..."):
                    try:
                        # Prepare data silently
                        X_train = train_data.drop('is_fraud', axis=1)
                        y_train = train_data['is_fraud']
                        mask = ~y_train.isna()
                        X_train = X_train[mask]
                        y_train = y_train[mask]
                        
                        # Train model with binary classification settings
                        model = RandomForestClassifier(
                            n_estimators=100,
                            random_state=42,
                            class_weight='balanced',
                            n_jobs=-1,
                            max_depth=10,  # Limit depth to prevent overfitting
                            min_samples_split=5,  # Minimum samples required to split
                            min_samples_leaf=2  # Minimum samples in leaf nodes
                        )
                        model.fit(X_train, y_train)
                        st.session_state.model = model
                    except Exception as e:
                        st.error(f"Error training model: {str(e)}")
        
        # Sidebar
        st.sidebar.title("Navigation")
        page = st.sidebar.radio("Go to", 
            ["Dataset Overview", 
             "Feature Analysis", 
             "Data Leakage Analysis",
             "Model Performance",
             "Fraud Prediction"])
        
        if page == "Dataset Overview":
            st.header("Dataset Overview")
            
            # Display basic statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Transactions", len(train_data) + len(test_data))
            with col2:
                fraud_rate = (train_data['is_fraud'].sum() + test_data['is_fraud'].sum()) / (len(train_data) + len(test_data)) * 100
                st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
            with col3:
                st.metric("Number of Features", train_data.shape[1] - 1)
            
            # Show sample data
            st.subheader("Sample Data")
            st.dataframe(train_data.head())
            
            # Distribution of transaction amounts
            st.subheader("Transaction Amount Distribution")
            fig = px.histogram(train_data, x='amt', 
                             color='is_fraud',
                             nbins=50,
                             title='Distribution of Transaction Amounts')
            st.plotly_chart(fig)
            
        elif page == "Feature Analysis":
            st.header("Feature Analysis")
            
            # Correlation heatmap
            st.subheader("Feature Correlation Heatmap")
            heatmap = plot_correlation_heatmap(train_data)
            st.plotly_chart(heatmap)
            
            # Feature distributions
            st.subheader("Feature Distributions")
            feature = st.selectbox("Select Feature", 
                                 options=[col for col in train_data.columns if col != 'is_fraud'])
            
            fig = px.histogram(train_data, x=feature, 
                             color='is_fraud',
                             marginal='box',
                             title=f'Distribution of {feature}')
            st.plotly_chart(fig)
            
        elif page == "Data Leakage Analysis":
            st.header("Data Leakage Analysis")
            
            # Run adversarial validation
            validator = AdversarialValidator(classifier_type='random_forest')
            results = validator.validate(train_data, test_data, exclude_cols=['is_fraud'])
            
            # Display results
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mean CV Score", f"{results['mean_cv_score']:.3f}")
            with col2:
                st.metric("Std CV Score", f"{results['std_cv_score']:.3f}")
            
            # Interpretation
            if results['mean_cv_score'] > 0.6:
                st.error("⚠️ High adversarial score indicates potential data leakage!")
            elif results['mean_cv_score'] > 0.55:
                st.warning("⚠️ Moderate adversarial score suggests possible minor data leakage.")
            else:
                st.success("✅ Low adversarial score suggests no significant data leakage.")
            
            # Feature importance from adversarial validation
            st.subheader("Feature Importance in Detecting Data Leakage")
            st.dataframe(results['feature_importance'])
            
        elif page == "Model Performance":
            st.header("Model Performance")
            
            if 'model' not in st.session_state:
                st.error("Model not trained. Please refresh the page.")
                return
            
            # Make predictions
            try:
                X_test = test_data.drop('is_fraud', axis=1)
                y_test = test_data['is_fraud']
                mask = ~y_test.isna()
                X_test = X_test[mask]
                y_test = y_test[mask]
                
                y_pred = st.session_state.model.predict(X_test)
                
                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                report = classification_report(y_test, y_pred, output_dict=True)
                
                # Handle both binary and multiclass cases
                if isinstance(report, dict):
                    if '1' in report:
                        # Binary classification case
                        with col1:
                            st.metric("Precision", f"{report['1']['precision']:.3f}")
                        with col2:
                            st.metric("Recall", f"{report['1']['recall']:.3f}")
                        with col3:
                            st.metric("F1-Score", f"{report['1']['f1-score']:.3f}")
                        with col4:
                            st.metric("Accuracy", f"{report['accuracy']:.3f}")
                    else:
                        # Multiclass case - use weighted average
                        with col1:
                            st.metric("Precision", f"{report['weighted avg']['precision']:.3f}")
                        with col2:
                            st.metric("Recall", f"{report['weighted avg']['recall']:.3f}")
                        with col3:
                            st.metric("F1-Score", f"{report['weighted avg']['f1-score']:.3f}")
                        with col4:
                            st.metric("Accuracy", f"{report['accuracy']:.3f}")
                
                # Confusion Matrix
                st.subheader("Confusion Matrix")
                cm_fig = plot_confusion_matrix(y_test, y_pred)
                st.pyplot(cm_fig)
                
                # Feature Importance
                st.subheader("Model Feature Importance")
                fi_fig = plot_feature_importance(st.session_state.model, X_test.columns)
                st.plotly_chart(fi_fig)
                
            except Exception as e:
                st.error(f"Error evaluating model: {str(e)}")
                st.error("Please check your data and try again.")
            
        elif page == "Fraud Prediction":
            st.header("Fraud Prediction")
            
            if 'model' not in st.session_state:
                st.error("Model not trained. Please refresh the page.")
                return
            
            # Create a simple input form
            col1, col2 = st.columns(2)
            
            with col1:
                amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0)
                hour = st.slider("Hour of Day", 0, 23, 12)
                day = st.slider("Day of Week", 0, 6, 3)
                
                # Get actual categories from the dataset
                categories = get_unique_categories(st.session_state.raw_data)
                category = st.selectbox("Transaction Category", options=categories)
            
            with col2:
                gender = st.selectbox("Gender", options=['M', 'F'])
                city_pop = st.number_input("City Population", min_value=0, value=50000)
            
            if st.button("Predict"):
                try:
                    # Calculate derived features
                    weekend = is_weekend(day)
                    night_transaction = is_night_hour(hour)
                    
                    # Create feature vector with default values for other features
                    features = pd.DataFrame([[
                        # Amount features
                        amount, 100.0, 20.0, amount/100.0, amount/200.0, amount-100.0, 10,
                        
                        # Temporal features
                        hour, day, 6, weekend, night_transaction,
                        
                        # Location features (using default values)
                        1.0, 1.0, 0.0, 0.2, city_pop,
                        
                        # Encoded categorical features
                        encode_categorical(category, st.session_state.category_mapping),
                        0,  # Default merchant encoded value
                        0.01, 0.01, 1000, 500,
                        
                        # Original location features (using default values)
                        40.0, -75.0, 40.1, -75.1
                    ]], columns=train_data.drop('is_fraud', axis=1).columns)
                    
                    # Make prediction
                    prediction = st.session_state.model.predict_proba(features)[0]
                    
                    # Display results
                    col1, col2, col3 = st.columns([1, 1, 1])
                    
                    with col1:
                        st.metric("Fraud Probability", f"{prediction[1]:.3%}")
                    
                    with col2:
                        if prediction[1] > 0.7:
                            st.error("⚠️ High risk of fraud!")
                        elif prediction[1] > 0.3:
                            st.warning("⚠️ Medium risk of fraud")
                        else:
                            st.success("✅ Transaction appears legitimate")
                    
                    # Display gauge chart
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = prediction[1] * 100,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Fraud Risk Score"},
                        gauge = {
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 30], 'color': "lightgreen"},
                                {'range': [30, 70], 'color': "yellow"},
                                {'range': [70, 100], 'color': "red"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 70
                            }
                        }
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig)
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
                    st.error("Please check your input values and try again.")
        
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.error("Please make sure the dataset is available and properly formatted.")

if __name__ == "__main__":
    main() 