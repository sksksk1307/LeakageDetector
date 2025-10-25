import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datetime import datetime
from adversarial_validator import AdversarialValidator

def load_and_preprocess_data(data_path: str):
    """
    Load and preprocess the credit card fraud dataset with enhanced feature engineering.
    
    Args:
        data_path: Path to the CSV file containing the fraud dataset
        
    Returns:
        Preprocessed training and test datasets
    """
    # Load the dataset
    df = pd.read_csv(data_path)
    
    # Clean target variable silently
    df = df.dropna(subset=['is_fraud'])
    
    # 1. Temporal Features
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
    df['hour'] = df['trans_date_trans_time'].dt.hour
    df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek
    df['month'] = df['trans_date_trans_time'].dt.month
    df['weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['night_transaction'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    
    # 2. Amount-based Features
    amount_stats = df.groupby('cc_num')['amt'].agg([
        ('mean_amount', 'mean'),
        ('std_amount', 'std'),
        ('max_amount', 'max'),
        ('min_amount', 'min'),
        ('transaction_count', 'count')
    ]).reset_index()
    
    df = df.merge(amount_stats, on='cc_num', how='left')
    
    # Amount ratios and differences
    df['amount_to_mean_ratio'] = df['amt'] / df['mean_amount']
    df['amount_to_max_ratio'] = df['amt'] / df['max_amount']
    df['amount_diff_from_mean'] = df['amt'] - df['mean_amount']
    
    # Handle infinite values silently
    df = df.replace([np.inf, -np.inf], np.nan)
    df['std_amount'] = df['std_amount'].fillna(0)
    
    # 3. Location-based Features
    df['trans_distance'] = np.sqrt(
        (df['lat'] - df['merch_lat'])**2 + 
        (df['long'] - df['merch_long'])**2
    )
    
    distance_stats = df.groupby('cc_num')['trans_distance'].agg([
        ('mean_distance', 'mean'),
        ('max_distance', 'max')
    ]).reset_index()
    
    df = df.merge(distance_stats, on='cc_num', how='left')
    df['distance_from_mean'] = df['trans_distance'] - df['mean_distance']
    df['distance_to_max_ratio'] = df['trans_distance'] / df['max_distance']
    
    # 4. Categorical Features
    label_encoders = {}
    for col in ['category', 'merchant']:
        label_encoders[col] = LabelEncoder()
        df[f'{col}_encoded'] = label_encoders[col].fit_transform(df[col])
    
    for col in ['category', 'merchant']:
        fraud_rates = df.groupby(col)['is_fraud'].agg(['mean', 'count']).reset_index()
        fraud_rates.columns = [col, f'{col}_fraud_rate', f'{col}_frequency']
        df = df.merge(fraud_rates, on=col, how='left')
    
    # 5. Feature Selection
    feature_columns = [
        'amt', 'mean_amount', 'std_amount', 'amount_to_mean_ratio',
        'amount_to_max_ratio', 'amount_diff_from_mean', 'transaction_count',
        'hour', 'day_of_week', 'month', 'weekend', 'night_transaction',
        'trans_distance', 'mean_distance', 'distance_from_mean',
        'distance_to_max_ratio', 'city_pop',
        'category_encoded', 'merchant_encoded',
        'category_fraud_rate', 'merchant_fraud_rate',
        'category_frequency', 'merchant_frequency',
        'merch_lat', 'merch_long', 'lat', 'long'
    ]
    
    # 6. Split the data
    X = df[feature_columns]
    y = df['is_fraud']
    
    # Handle any remaining missing values silently
    X = X.fillna(0)
    mask = ~y.isna()
    X = X[mask]
    y = y[mask]
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 7. Scale the features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns
    )
    
    # Add back the target variable
    train_data = X_train_scaled.copy()
    train_data['is_fraud'] = y_train
    test_data = X_test_scaled.copy()
    test_data['is_fraud'] = y_test
    
    return train_data, test_data

def analyze_leakage(train_data: pd.DataFrame, test_data: pd.DataFrame):
    """
    Analyze potential data leakage in credit card fraud detection dataset.
    
    Args:
        train_data: Training dataset
        test_data: Test dataset
    """
    # Initialize the validator
    print("\nInitializing AdversarialValidator...")
    validator = AdversarialValidator(classifier_type='random_forest')
    
    # Perform validation (exclude the target variable)
    print("\nPerforming adversarial validation...")
    results = validator.validate(train_data, test_data, exclude_cols=['is_fraud'])
    
    # Print results
    print("\nValidation Results:")
    print(f"Mean CV Score: {results['mean_cv_score']:.3f}")
    print(f"Std CV Score: {results['std_cv_score']:.3f}")
    
    # Interpret results
    if results['mean_cv_score'] > 0.6:
        print("\nWARNING: High adversarial score (> 0.6) indicates potential data leakage!")
        print("This means the model can distinguish between train and test sets,")
        print("which suggests systematic differences between the sets.")
    elif results['mean_cv_score'] > 0.55:
        print("\nCAUTION: Moderate adversarial score (0.55-0.6) suggests possible minor data leakage.")
    else:
        print("\nGOOD: Low adversarial score suggests no significant data leakage.")
    
    return results

def main():
    """Main function to run the credit card fraud data leakage analysis."""
    try:
        # Load and preprocess the data
        train_data, test_data = load_and_preprocess_data('credit_card_transactions.csv')
        
        # Analyze potential data leakage
        results = analyze_leakage(train_data, test_data)
        
        print("\nAnalysis complete! Review the results above to identify potential data leakage issues.")
        
    except FileNotFoundError:
        print("\nError: Could not find the credit card fraud dataset.")
        print("Please ensure 'credit_card_transactions.csv' is in the current directory.")
        print("The dataset should contain fraud transactions with 'is_fraud' as the target column.")
    
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        print("Please check your dataset format and try again.")

if __name__ == "__main__":
    main() 