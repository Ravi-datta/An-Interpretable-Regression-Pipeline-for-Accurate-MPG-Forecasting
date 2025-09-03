"""
Feature engineering pipeline for the Auto MPG dataset.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
import joblib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class FeaturePipeline(BaseEstimator, TransformerMixin):
    """
    Complete feature engineering pipeline for Auto MPG data.
    
    Handles:
    - Missing value imputation
    - Feature scaling
    - Data type conversions
    - Feature engineering
    """
    
    def __init__(self, save_path: str = None):
        """
        Initialize the feature pipeline.
        
        Args:
            save_path: Path to save the fitted pipeline
        """
        self.save_path = save_path
        self.pipeline = None
        self.feature_names_ = None
        
    def _create_pipeline(self):
        """Create the preprocessing pipeline."""
        
        # Define numeric features
        numeric_features = ['cylinders', 'displacement', 'horsepower', 'weight', 
                          'acceleration', 'model_year']
        
        # Define categorical features
        categorical_features = ['origin']
        
        # Numeric preprocessing
        numeric_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical preprocessing
        categorical_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', LabelEncoder())
        ])
        
        # Combine transformers
        self.pipeline = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ],
            remainder='drop'
        )
        
        logger.info("Feature pipeline created successfully")
    
    def fit(self, X, y=None):
        """
        Fit the feature pipeline.
        
        Args:
            X: Input features DataFrame
            y: Target values (optional)
            
        Returns:
            self
        """
        if self.pipeline is None:
            self._create_pipeline()
        
        # Fit the pipeline
        X_transformed = self.pipeline.fit_transform(X)
        
        # Store feature names
        self.feature_names_ = self._get_feature_names(X)
        
        logger.info(f"Feature pipeline fitted with {len(self.feature_names_)} features")
        
        # Save pipeline if path is provided
        if self.save_path:
            self.save()
        
        return self
    
    def transform(self, X):
        """
        Transform input features.
        
        Args:
            X: Input features DataFrame
            
        Returns:
            Transformed features array
        """
        if self.pipeline is None:
            raise ValueError("Pipeline must be fitted before transforming")
        
        return self.pipeline.transform(X)
    
    def fit_transform(self, X, y=None):
        """
        Fit and transform in one step.
        
        Args:
            X: Input features DataFrame
            y: Target values (optional)
            
        Returns:
            Transformed features array
        """
        return self.fit(X, y).transform(X)
    
    def _get_feature_names(self, X):
        """Get feature names after transformation."""
        feature_names = []
        
        # Get numeric feature names
        numeric_features = ['cylinders', 'displacement', 'horsepower', 'weight', 
                          'acceleration', 'model_year']
        feature_names.extend(numeric_features)
        
        # Get categorical feature names (after encoding)
        categorical_features = ['origin']
        for cat_feature in categorical_features:
            if cat_feature in X.columns:
                unique_values = X[cat_feature].dropna().unique()
                for val in sorted(unique_values):
                    feature_names.append(f"{cat_feature}_{val}")
        
        return feature_names
    
    def get_feature_names(self):
        """Get the feature names after transformation."""
        if self.feature_names_ is None:
            raise ValueError("Pipeline must be fitted before getting feature names")
        return self.feature_names_
    
    def save(self, path: str = None):
        """
        Save the fitted pipeline.
        
        Args:
            path: Path to save the pipeline (overrides save_path if provided)
        """
        save_path = path or self.save_path
        if save_path is None:
            raise ValueError("No save path provided")
        
        # Create directory if it doesn't exist
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save the pipeline
        joblib.dump(self.pipeline, save_path)
        logger.info(f"Feature pipeline saved to {save_path}")
    
    def load(self, path: str):
        """
        Load a fitted pipeline.
        
        Args:
            path: Path to the saved pipeline
        """
        self.pipeline = joblib.load(path)
        logger.info(f"Feature pipeline loaded from {path}")
        return self

class FeatureEngineer:
    """
    Additional feature engineering utilities.
    """
    
    @staticmethod
    def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional interaction features
        """
        df = df.copy()
        
        # Power-to-weight ratio
        if 'horsepower' in df.columns and 'weight' in df.columns:
            df['power_to_weight'] = df['horsepower'] / df['weight']
        
        # Displacement per cylinder
        if 'displacement' in df.columns and 'cylinders' in df.columns:
            df['displacement_per_cylinder'] = df['displacement'] / df['cylinders']
        
        # Weight per cylinder
        if 'weight' in df.columns and 'cylinders' in df.columns:
            df['weight_per_cylinder'] = df['weight'] / df['cylinders']
        
        # Efficiency features
        if 'horsepower' in df.columns and 'displacement' in df.columns:
            df['hp_per_displacement'] = df['horsepower'] / df['displacement']
        
        return df
    
    @staticmethod
    def create_polynomial_features(df: pd.DataFrame, degree: int = 2) -> pd.DataFrame:
        """
        Create polynomial features for numeric columns.
        
        Args:
            df: Input DataFrame
            degree: Degree of polynomial features
            
        Returns:
            DataFrame with polynomial features
        """
        from sklearn.preprocessing import PolynomialFeatures
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_data = df[numeric_cols]
        
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        poly_features = poly.fit_transform(numeric_data)
        
        # Create feature names
        feature_names = poly.get_feature_names_out(numeric_cols)
        
        # Create DataFrame with polynomial features
        poly_df = pd.DataFrame(poly_features, columns=feature_names, index=df.index)
        
        # Combine with original data
        result = pd.concat([df, poly_df], axis=1)
        
        return result
    
    @staticmethod
    def handle_missing_values(df: pd.DataFrame, strategy: str = 'median') -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            strategy: Imputation strategy ('median', 'mean', 'most_frequent')
            
        Returns:
            DataFrame with missing values handled
        """
        df = df.copy()
        
        # Separate numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        # Impute numeric columns
        if len(numeric_cols) > 0:
            if strategy == 'median':
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            elif strategy == 'mean':
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        
        # Impute categorical columns
        if len(categorical_cols) > 0:
            df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])
        
        return df
    
    @staticmethod
    def detect_outliers(df: pd.DataFrame, method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
        """
        Detect outliers in numeric columns.
        
        Args:
            df: Input DataFrame
            method: Outlier detection method ('iqr', 'zscore')
            threshold: Threshold for outlier detection
            
        Returns:
            DataFrame with outlier flags
        """
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                df[f'{col}_outlier'] = (df[col] < lower_bound) | (df[col] > upper_bound)
            
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df[f'{col}_outlier'] = z_scores > threshold
        
        return df

