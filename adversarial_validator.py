import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Dict, Union
import warnings
warnings.filterwarnings('ignore')

class AdversarialValidator:
    """
    A class to perform adversarial validation to detect data leakage.
    """
    def __init__(self, classifier_type='random_forest', sample_size=10000):
        """
        Initialize the AdversarialValidator.
        
        Args:
            classifier_type: Type of classifier to use ('random_forest' or 'xgboost')
            sample_size: Number of samples to use for analysis (default: 10000)
        """
        self.classifier_type = classifier_type
        self.sample_size = sample_size
        self.classifier = None
        self.feature_importance = None
    
    def _prepare_data(self, train_data, test_data, exclude_cols=None):
        """
        Prepare data for adversarial validation by combining train and test sets.
        
        Args:
            train_data: Training dataset
            test_data: Test dataset
            exclude_cols: Columns to exclude from analysis
            
        Returns:
            Combined features and labels
        """
        if exclude_cols is None:
            exclude_cols = []
        
        # Sample data if it's too large
        if len(train_data) > self.sample_size:
            train_data = train_data.sample(n=self.sample_size, random_state=42)
        if len(test_data) > self.sample_size:
            test_data = test_data.sample(n=self.sample_size, random_state=42)
        
        # Combine train and test data
        combined_data = pd.concat([train_data, test_data], axis=0)
        
        # Create labels (1 for test data, 0 for train data)
        labels = np.concatenate([np.zeros(len(train_data)), np.ones(len(test_data))])
        
        # Select features
        feature_cols = [col for col in combined_data.columns if col not in exclude_cols]
        features = combined_data[feature_cols]
        
        return features, labels
    
    def _train_classifier(self, X, y):
        """
        Train the classifier for adversarial validation.
        
        Args:
            X: Feature matrix
            y: Labels
        """
        if self.classifier_type == 'random_forest':
            self.classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,  # Limit depth to prevent overfitting
                random_state=42,
                n_jobs=-1
            )
        elif self.classifier_type == 'xgboost':
            self.classifier = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42,
                n_jobs=-1
            )
        
        self.classifier.fit(X, y)
        
        # Get feature importance
        if self.classifier_type == 'random_forest':
            self.feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': self.classifier.feature_importances_
            })
        else:  # xgboost
            self.feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': self.classifier.feature_importances_
            })
        
        self.feature_importance = self.feature_importance.sort_values('importance', ascending=False)
    
    def validate(self, train_data, test_data, exclude_cols=None):
        """
        Perform adversarial validation to detect data leakage.
        
        Args:
            train_data: Training dataset
            test_data: Test dataset
            exclude_cols: Columns to exclude from analysis
            
        Returns:
            Dictionary containing validation results
        """
        # Prepare data
        X, y = self._prepare_data(train_data, test_data, exclude_cols)
        
        # Train classifier
        self._train_classifier(X, y)
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            self.classifier, X, y,
            cv=5,
            scoring='roc_auc',
            n_jobs=-1
        )
        
        return {
            'mean_cv_score': cv_scores.mean(),
            'std_cv_score': cv_scores.std(),
            'feature_importance': self.feature_importance
        }
    
    def plot_feature_importance(self, top_n: int = 10):
        """
        Plot feature importance.
        
        Args:
            top_n: Number of top features to plot
        """
        if self.feature_importance is None:
            raise ValueError("Run validate() first to get feature importance")
            
        plt.figure(figsize=(10, 6))
        top_features = self.feature_importance.head(top_n)
        sns.barplot(x=top_features.values, y=top_features.index)
        plt.title(f'Top {top_n} Most Important Features for Detecting Data Leakage')
        plt.xlabel('Feature Importance')
        plt.tight_layout()
        plt.show()
        
    def get_leaky_features(self, threshold: float = 0.1) -> List[str]:
        """
        Get list of potentially leaky features.
        
        Args:
            threshold: Importance threshold for considering a feature as leaky
            
        Returns:
            List of potentially leaky features
        """
        if self.feature_importance is None:
            raise ValueError("Run validate() first to get feature importance")
            
        return list(self.feature_importance[self.feature_importance > threshold].index) 