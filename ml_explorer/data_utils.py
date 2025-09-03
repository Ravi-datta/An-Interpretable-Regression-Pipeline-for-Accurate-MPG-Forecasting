"""
Data utilities for the Auto MPG dataset.
"""

import os
import pandas as pd
import numpy as np
from urllib.request import urlretrieve
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Dataset URLs
UCI_AUTO_MPG_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
UCI_AUTO_MPG_NAMES_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto.names"

# Column names for the Auto MPG dataset
COLUMN_NAMES = [
    'mpg', 'cylinders', 'displacement', 'horsepower', 'weight',
    'acceleration', 'model_year', 'origin', 'car_name'
]

def download_dataset(data_dir: str = "data") -> str:
    """
    Download the Auto MPG dataset from UCI repository.
    
    Args:
        data_dir: Directory to save the dataset
        
    Returns:
        Path to the downloaded dataset
    """
    data_path = Path(data_dir)
    data_path.mkdir(exist_ok=True)
    
    dataset_path = data_path / "auto-mpg.data"
    names_path = data_path / "auto.names"
    
    if not dataset_path.exists():
        logger.info(f"Downloading Auto MPG dataset to {dataset_path}")
        urlretrieve(UCI_AUTO_MPG_URL, dataset_path)
        logger.info("Dataset downloaded successfully")
    else:
        logger.info("Dataset already exists")
    
    if not names_path.exists():
        logger.info(f"Downloading column names to {names_path}")
        urlretrieve(UCI_AUTO_MPG_NAMES_URL, names_path)
        logger.info("Column names downloaded successfully")
    
    return str(dataset_path)

def load_data(data_path: str = None, drop_car_name: bool = True) -> pd.DataFrame:
    """
    Load the Auto MPG dataset.
    
    Args:
        data_path: Path to the dataset file. If None, downloads automatically
        drop_car_name: Whether to drop the car_name column
        
    Returns:
        DataFrame with the Auto MPG data
    """
    if data_path is None:
        data_path = download_dataset()
    
    # Read the data with proper column names
    df = pd.read_csv(
        data_path,
        names=COLUMN_NAMES,
        delim_whitespace=True,
        na_values='?'
    )
    
    # Drop car_name column if requested
    if drop_car_name:
        df = df.drop('car_name', axis=1)
    
    logger.info(f"Loaded dataset with shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    
    return df

def get_feature_columns() -> list:
    """Get the feature column names (excluding target)."""
    return [col for col in COLUMN_NAMES if col not in ['mpg', 'car_name']]

def get_target_column() -> str:
    """Get the target column name."""
    return 'mpg'

def split_data(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2, 
               random_state: int = 42) -> tuple:
    """
    Split data into train, validation, and test sets.
    
    Args:
        df: Input DataFrame
        test_size: Proportion for test set
        val_size: Proportion for validation set (from remaining data)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    from sklearn.model_selection import train_test_split
    
    # Separate features and target
    feature_cols = get_feature_columns()
    target_col = get_target_column()
    
    X = df[feature_cols]
    y = df[target_col]
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Second split: train vs val
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state
    )
    
    logger.info(f"Train set: {X_train.shape[0]} samples")
    logger.info(f"Validation set: {X_val.shape[0]} samples")
    logger.info(f"Test set: {X_test.shape[0]} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def get_sample_data() -> dict:
    """
    Get a sample data point for testing predictions.
    
    Returns:
        Dictionary with sample feature values
    """
    return {
        'cylinders': 4,
        'displacement': 120.0,
        'horsepower': 88.0,
        'weight': 3000.0,
        'acceleration': 15.0,
        'model_year': 75,
        'origin': 1
    }

