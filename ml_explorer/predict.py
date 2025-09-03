"""
Prediction module for Auto MPG models.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Union, List

import pandas as pd
import numpy as np
import joblib

from .data_utils import get_feature_columns, get_sample_data
from .features import FeaturePipeline

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MPGPredictor:
    """
    MPG prediction class for making predictions with trained models.
    """
    
    def __init__(self, artifacts_dir: str = "artifacts"):
        """
        Initialize the predictor.
        
        Args:
            artifacts_dir: Directory containing model artifacts
        """
        self.artifacts_dir = Path(artifacts_dir)
        self.models = {}
        self.feature_pipeline = None
        self.metrics = {}
        
        # Load artifacts
        self._load_artifacts()
    
    def _load_artifacts(self):
        """Load model artifacts and feature pipeline."""
        try:
            # Load feature pipeline
            pipeline_path = self.artifacts_dir / "feature_pipeline.pkl"
            if pipeline_path.exists():
                self.feature_pipeline = FeaturePipeline()
                self.feature_pipeline.load(str(pipeline_path))
                logger.info("Feature pipeline loaded successfully")
            else:
                raise FileNotFoundError(f"Feature pipeline not found at {pipeline_path}")
            
            # Load models
            model_files = list(self.artifacts_dir.glob("*.pkl"))
            model_files = [f for f in model_files if f.name != "feature_pipeline.pkl"]
            
            for model_file in model_files:
                model_name = model_file.stem
                self.models[model_name] = joblib.load(model_file)
                logger.info(f"Loaded model: {model_name}")
            
            # Load metrics
            metrics_path = self.artifacts_dir / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path, 'r') as f:
                    self.metrics = json.load(f)
                logger.info("Metrics loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading artifacts: {e}")
            raise
    
    def validate_input(self, data: Union[Dict, pd.DataFrame]) -> pd.DataFrame:
        """
        Validate and prepare input data.
        
        Args:
            data: Input data as dictionary or DataFrame
            
        Returns:
            Validated DataFrame
        """
        if isinstance(data, dict):
            # Convert dictionary to DataFrame
            df = pd.DataFrame([data])
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise ValueError("Input must be a dictionary or DataFrame")
        
        # Check required columns
        required_columns = get_feature_columns()
        missing_columns = set(required_columns) - set(df.columns)
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Select only required columns
        df = df[required_columns]
        
        # Check for missing values
        missing_values = df.isnull().sum()
        if missing_values.any():
            logger.warning(f"Missing values found: {missing_values[missing_values > 0]}")
        
        return df
    
    def predict(self, data: Union[Dict, pd.DataFrame], model_name: str = None) -> Dict[str, Any]:
        """
        Make predictions using the specified model.
        
        Args:
            data: Input data
            model_name: Name of the model to use. If None, uses the best model
            
        Returns:
            Dictionary with predictions and metadata
        """
        # Validate input
        df = self.validate_input(data)
        
        # Select model
        if model_name is None:
            # Use best model based on R² score
            if self.metrics:
                best_model = max(self.metrics.keys(), 
                               key=lambda x: self.metrics[x]['test']['r2'])
                model_name = best_model
                logger.info(f"Using best model: {model_name}")
            else:
                # Use first available model
                model_name = list(self.models.keys())[0]
                logger.info(f"Using model: {model_name}")
        
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(self.models.keys())}")
        
        model = self.models[model_name]
        
        # Transform features
        X_transformed = self.feature_pipeline.transform(df)
        
        # Make prediction
        prediction = model.predict(X_transformed)[0]
        
        # Prepare result
        result = {
            'prediction': float(prediction),
            'model_used': model_name,
            'input_features': df.iloc[0].to_dict()
        }
        
        # Add model performance info if available
        if model_name in self.metrics:
            result['model_performance'] = {
                'test_r2': self.metrics[model_name]['test']['r2'],
                'test_mae': self.metrics[model_name]['test']['mae'],
                'test_rmse': self.metrics[model_name]['test']['rmse']
            }
        
        return result
    
    def predict_all_models(self, data: Union[Dict, pd.DataFrame]) -> Dict[str, Any]:
        """
        Make predictions using all available models.
        
        Args:
            data: Input data
            
        Returns:
            Dictionary with predictions from all models
        """
        df = self.validate_input(data)
        X_transformed = self.feature_pipeline.transform(df)
        
        predictions = {}
        
        for model_name, model in self.models.items():
            prediction = model.predict(X_transformed)[0]
            predictions[model_name] = {
                'prediction': float(prediction),
                'model_performance': self.metrics.get(model_name, {})
            }
        
        return {
            'predictions': predictions,
            'input_features': df.iloc[0].to_dict()
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about available models.
        
        Returns:
            Dictionary with model information
        """
        info = {
            'available_models': list(self.models.keys()),
            'feature_pipeline_loaded': self.feature_pipeline is not None,
            'metrics_available': bool(self.metrics)
        }
        
        if self.metrics:
            info['model_performance'] = {}
            for model_name, metrics in self.metrics.items():
                info['model_performance'][model_name] = {
                    'test_r2': metrics['test']['r2'],
                    'test_mae': metrics['test']['mae'],
                    'test_rmse': metrics['test']['rmse']
                }
        
        return info

def load_input_data(input_source: str) -> Union[Dict, pd.DataFrame]:
    """
    Load input data from various sources.
    
    Args:
        input_source: Input source (JSON string, file path, or 'sample')
        
    Returns:
        Input data as dictionary or DataFrame
    """
    if input_source.lower() == 'sample':
        # Use sample data
        return get_sample_data()
    
    elif input_source.endswith('.json'):
        # Load from JSON file
        with open(input_source, 'r') as f:
            return json.load(f)
    
    elif input_source.endswith('.csv'):
        # Load from CSV file
        return pd.read_csv(input_source)
    
    else:
        # Try to parse as JSON string
        try:
            return json.loads(input_source)
        except json.JSONDecodeError:
            raise ValueError("Input must be a valid JSON string, file path, or 'sample'")

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description="Make MPG predictions")
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input data: JSON string, file path (.json/.csv), or "sample"'
    )
    parser.add_argument(
        '--model', '-m',
        help='Model to use for prediction (default: best model)'
    )
    parser.add_argument(
        '--all-models',
        action='store_true',
        help='Predict using all available models'
    )
    parser.add_argument(
        '--artifacts-dir',
        default='artifacts',
        help='Directory containing model artifacts'
    )
    parser.add_argument(
        '--output', '-o',
        help='Output file for results (default: print to stdout)'
    )
    parser.add_argument(
        '--info',
        action='store_true',
        help='Show model information and exit'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize predictor
        predictor = MPGPredictor(artifacts_dir=args.artifacts_dir)
        
        # Show model info if requested
        if args.info:
            info = predictor.get_model_info()
            print(json.dumps(info, indent=2))
            return
        
        # Load input data
        input_data = load_input_data(args.input)
        
        # Make predictions
        if args.all_models:
            result = predictor.predict_all_models(input_data)
        else:
            result = predictor.predict(input_data, model_name=args.model)
        
        # Format output
        output_json = json.dumps(result, indent=2)
        
        # Save or print results
        if args.output:
            with open(args.output, 'w') as f:
                f.write(output_json)
            print(f"Results saved to {args.output}")
        else:
            print(output_json)
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

