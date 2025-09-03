"""
Training module for Auto MPG prediction models.
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Install with: pip install xgboost")

from .data_utils import load_data, split_data, get_feature_columns, get_target_column
from .features import FeaturePipeline

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Model trainer for Auto MPG prediction.
    """
    
    def __init__(self, artifacts_dir: str = "artifacts", random_state: int = 42):
        """
        Initialize the model trainer.
        
        Args:
            artifacts_dir: Directory to save model artifacts
            random_state: Random seed for reproducibility
        """
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(exist_ok=True)
        self.random_state = random_state
        self.models = {}
        self.metrics = {}
        self.feature_pipeline = None
        
    def load_and_prepare_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, 
                                            pd.Series, pd.Series, pd.Series]:
        """
        Load and prepare the dataset.
        
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("Loading Auto MPG dataset...")
        df = load_data()
        
        logger.info("Splitting data into train/validation/test sets...")
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(
            df, random_state=self.random_state
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_models(self) -> Dict[str, Any]:
        """
        Create model instances.
        
        Returns:
            Dictionary of model instances
        """
        models = {
            'linear_regression': LinearRegression(random_state=self.random_state),
            'random_forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1
            )
        }
        
        if XGBOOST_AVAILABLE:
            models['xgboost'] = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                n_jobs=-1
            )
        
        return models
    
    def train_models(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """
        Train all models.
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Returns:
            Dictionary of trained models
        """
        logger.info("Creating feature pipeline...")
        self.feature_pipeline = FeaturePipeline(
            save_path=str(self.artifacts_dir / "feature_pipeline.pkl")
        )
        
        # Fit feature pipeline
        X_train_transformed = self.feature_pipeline.fit_transform(X_train)
        
        # Create and train models
        models = self.create_models()
        trained_models = {}
        
        for name, model in models.items():
            logger.info(f"Training {name}...")
            start_time = time.time()
            
            model.fit(X_train_transformed, y_train)
            training_time = time.time() - start_time
            
            trained_models[name] = {
                'model': model,
                'training_time': training_time
            }
            
            logger.info(f"{name} trained in {training_time:.2f} seconds")
        
        return trained_models
    
    def evaluate_model(self, model: Any, X: pd.DataFrame, y: pd.Series, 
                      cv_folds: int = 5) -> Dict[str, float]:
        """
        Evaluate a single model.
        
        Args:
            model: Trained model
            X: Features
            y: Targets
            cv_folds: Number of CV folds
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Transform features
        X_transformed = self.feature_pipeline.transform(X)
        
        # Make predictions
        y_pred = model.predict(X_transformed)
        
        # Calculate metrics
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(
            model, X_transformed, y, 
            cv=KFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state),
            scoring='r2'
        )
        
        return {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'cv_r2_mean': cv_scores.mean(),
            'cv_r2_std': cv_scores.std()
        }
    
    def evaluate_models(self, trained_models: Dict[str, Any], 
                       X_val: pd.DataFrame, y_val: pd.Series,
                       X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all models.
        
        Args:
            trained_models: Dictionary of trained models
            X_val: Validation features
            y_val: Validation targets
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary of evaluation metrics for each model
        """
        metrics = {}
        
        for name, model_info in trained_models.items():
            logger.info(f"Evaluating {name}...")
            
            model = model_info['model']
            
            # Validation metrics
            val_metrics = self.evaluate_model(model, X_val, y_val)
            
            # Test metrics
            test_metrics = self.evaluate_model(model, X_test, y_test)
            
            metrics[name] = {
                'validation': val_metrics,
                'test': test_metrics,
                'training_time': model_info['training_time']
            }
        
        return metrics
    
    def get_feature_importance(self, model: Any, model_name: str) -> Dict[str, float]:
        """
        Get feature importance for a model.
        
        Args:
            model: Trained model
            model_name: Name of the model
            
        Returns:
            Dictionary of feature importance scores
        """
        feature_names = self.feature_pipeline.get_feature_names()
        
        if model_name == 'linear_regression':
            # For linear regression, use coefficients
            importance = np.abs(model.coef_)
        elif model_name == 'random_forest':
            # For random forest, use feature importances
            importance = model.feature_importances_
        elif model_name == 'xgboost':
            # For XGBoost, use feature importances
            importance = model.feature_importances_
        else:
            return {}
        
        # Create feature importance dictionary
        feature_importance = dict(zip(feature_names, importance))
        
        # Sort by importance
        feature_importance = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
        
        return feature_importance
    
    def save_artifacts(self, trained_models: Dict[str, Any], 
                      metrics: Dict[str, Dict[str, float]]):
        """
        Save model artifacts and metrics.
        
        Args:
            trained_models: Dictionary of trained models
            metrics: Dictionary of evaluation metrics
        """
        logger.info("Saving model artifacts...")
        
        # Save models
        for name, model_info in trained_models.items():
            model_path = self.artifacts_dir / f"{name}.pkl"
            joblib.dump(model_info['model'], model_path)
            logger.info(f"Saved {name} to {model_path}")
        
        # Save metrics
        metrics_path = self.artifacts_dir / "metrics.json"
        
        # Add feature importance to metrics
        for name, model_info in trained_models.items():
            model = model_info['model']
            feature_importance = self.get_feature_importance(model, name)
            metrics[name]['feature_importance'] = feature_importance
        
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        
        logger.info(f"Saved metrics to {metrics_path}")
        
        # Save feature pipeline
        self.feature_pipeline.save()
    
    def print_results(self, metrics: Dict[str, Dict[str, float]]):
        """
        Print training results.
        
        Args:
            metrics: Dictionary of evaluation metrics
        """
        print("\n" + "="*60)
        print("MODEL TRAINING RESULTS")
        print("="*60)
        
        # Print model comparison table
        print(f"\n{'Model':<20} {'MAE':<8} {'RMSE':<8} {'R²':<8} {'CV R²':<10} {'Time':<8}")
        print("-" * 70)
        
        for name, model_metrics in metrics.items():
            test_metrics = model_metrics['test']
            val_metrics = model_metrics['validation']
            training_time = model_metrics['training_time']
            
            print(f"{name:<20} {test_metrics['mae']:<8.2f} {test_metrics['rmse']:<8.2f} "
                  f"{test_metrics['r2']:<8.3f} {val_metrics['cv_r2_mean']:<8.3f} "
                  f"{training_time:<8.2f}s")
        
        # Find best model
        best_model = max(metrics.keys(), 
                        key=lambda x: metrics[x]['test']['r2'])
        best_r2 = metrics[best_model]['test']['r2']
        
        print(f"\nBest Model: {best_model} (R² = {best_r2:.3f})")
        
        # Print feature importance for best model
        if 'feature_importance' in metrics[best_model]:
            print(f"\nTop 5 Most Important Features ({best_model}):")
            feature_importance = metrics[best_model]['feature_importance']
            for i, (feature, importance) in enumerate(list(feature_importance.items())[:5]):
                print(f"  {i+1}. {feature}: {importance:.4f}")
    
    def run_training(self) -> Dict[str, Any]:
        """
        Run the complete training pipeline.
        
        Returns:
            Dictionary of training results
        """
        logger.info("Starting model training pipeline...")
        
        # Load and prepare data
        X_train, X_val, X_test, y_train, y_val, y_test = self.load_and_prepare_data()
        
        # Train models
        trained_models = self.train_models(X_train, y_train)
        
        # Evaluate models
        metrics = self.evaluate_models(trained_models, X_val, y_val, X_test, y_test)
        
        # Save artifacts
        self.save_artifacts(trained_models, metrics)
        
        # Print results
        self.print_results(metrics)
        
        logger.info("Training pipeline completed successfully!")
        
        return {
            'models': trained_models,
            'metrics': metrics,
            'feature_pipeline': self.feature_pipeline
        }

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description="Train Auto MPG prediction models")
    parser.add_argument(
        '--artifacts-dir', 
        default='artifacts',
        help='Directory to save model artifacts'
    )
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Only evaluate existing models (skip training)'
    )
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = ModelTrainer(
        artifacts_dir=args.artifacts_dir,
        random_state=args.random_state
    )
    
    if args.eval_only:
        logger.info("Evaluation mode - loading existing models...")
        # TODO: Implement evaluation-only mode
        print("Evaluation-only mode not yet implemented")
    else:
        # Run training
        trainer.run_training()

if __name__ == "__main__":
    main()

