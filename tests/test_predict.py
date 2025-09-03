"""
Integration tests for prediction functionality.
"""

import pytest
import pandas as pd
import numpy as np
import json
import tempfile
from pathlib import Path
import joblib

from ml_explorer.predict import MPGPredictor, load_input_data
from ml_explorer.train import ModelTrainer
from ml_explorer.data_utils import get_sample_data, get_feature_columns
from ml_explorer.features import FeaturePipeline

class TestMPGPredictor:
    """Test cases for MPGPredictor class."""
    
    def setup_method(self):
        """Set up test environment with trained models."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.artifacts_dir = Path(self.temp_dir.name) / "artifacts"
        self.artifacts_dir.mkdir(exist_ok=True)
        
        # Create a simple mock model and pipeline for testing
        self._create_mock_artifacts()
    
    def teardown_method(self):
        """Clean up test environment."""
        self.temp_dir.cleanup()
    
    def _create_mock_artifacts(self):
        """Create mock model artifacts for testing."""
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import StandardScaler
        
        # Create sample data for fitting
        sample_data = pd.DataFrame({
            'cylinders': [4, 6, 8, 4, 6],
            'displacement': [120.0, 200.0, 350.0, 110.0, 180.0],
            'horsepower': [88.0, 120.0, 200.0, 85.0, 110.0],
            'weight': [3000.0, 3500.0, 4000.0, 2800.0, 3200.0],
            'acceleration': [15.0, 12.0, 10.0, 16.0, 13.0],
            'model_year': [75, 76, 77, 78, 79],
            'origin': [1, 2, 1, 3, 2]
        })
        
        # Create and fit feature pipeline
        pipeline = FeaturePipeline()
        pipeline.fit(sample_data)
        pipeline.save(str(self.artifacts_dir / "feature_pipeline.pkl"))
        
        # Create and fit a simple model
        X_transformed = pipeline.transform(sample_data)
        y = np.array([25.0, 20.0, 15.0, 28.0, 22.0])  # Mock MPG values
        
        model = LinearRegression()
        model.fit(X_transformed, y)
        
        # Save model
        joblib.dump(model, self.artifacts_dir / "linear_regression.pkl")
        
        # Create mock metrics
        metrics = {
            'linear_regression': {
                'test': {
                    'r2': 0.85,
                    'mae': 2.1,
                    'rmse': 2.8
                },
                'validation': {
                    'r2': 0.83,
                    'mae': 2.2,
                    'rmse': 2.9
                }
            }
        }
        
        with open(self.artifacts_dir / "metrics.json", 'w') as f:
            json.dump(metrics, f)
    
    def test_predictor_initialization(self):
        """Test MPGPredictor initialization."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        assert predictor.feature_pipeline is not None
        assert len(predictor.models) > 0
        assert 'linear_regression' in predictor.models
        assert predictor.metrics is not None
    
    def test_validate_input_dict(self):
        """Test input validation with dictionary input."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        input_data = get_sample_data()
        validated = predictor.validate_input(input_data)
        
        assert isinstance(validated, pd.DataFrame)
        assert validated.shape[0] == 1
        assert set(validated.columns) == set(get_feature_columns())
    
    def test_validate_input_dataframe(self):
        """Test input validation with DataFrame input."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        input_data = pd.DataFrame([get_sample_data()])
        validated = predictor.validate_input(input_data)
        
        assert isinstance(validated, pd.DataFrame)
        assert validated.shape[0] == 1
        assert set(validated.columns) == set(get_feature_columns())
    
    def test_validate_input_missing_columns(self):
        """Test input validation with missing columns."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        input_data = {'cylinders': 4, 'displacement': 120.0}  # Missing columns
        
        with pytest.raises(ValueError, match="Missing required columns"):
            predictor.validate_input(input_data)
    
    def test_predict_single_model(self):
        """Test prediction with single model."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        input_data = get_sample_data()
        result = predictor.predict(input_data)
        
        assert 'prediction' in result
        assert 'model_used' in result
        assert 'input_features' in result
        assert isinstance(result['prediction'], float)
        assert result['model_used'] == 'linear_regression'
        assert 'model_performance' in result
    
    def test_predict_all_models(self):
        """Test prediction with all models."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        input_data = get_sample_data()
        result = predictor.predict_all_models(input_data)
        
        assert 'predictions' in result
        assert 'input_features' in result
        assert 'linear_regression' in result['predictions']
        assert 'prediction' in result['predictions']['linear_regression']
    
    def test_get_model_info(self):
        """Test getting model information."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        info = predictor.get_model_info()
        
        assert 'available_models' in info
        assert 'feature_pipeline_loaded' in info
        assert 'metrics_available' in info
        assert 'linear_regression' in info['available_models']
        assert info['feature_pipeline_loaded'] is True
        assert info['metrics_available'] is True
    
    def test_predict_with_specific_model(self):
        """Test prediction with specific model."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        input_data = get_sample_data()
        result = predictor.predict(input_data, model_name='linear_regression')
        
        assert result['model_used'] == 'linear_regression'
        assert 'prediction' in result
    
    def test_predict_with_invalid_model(self):
        """Test prediction with invalid model name."""
        predictor = MPGPredictor(artifacts_dir=str(self.artifacts_dir))
        
        input_data = get_sample_data()
        
        with pytest.raises(ValueError, match="Model 'invalid_model' not found"):
            predictor.predict(input_data, model_name='invalid_model')

class TestLoadInputData:
    """Test cases for load_input_data function."""
    
    def test_load_sample_data(self):
        """Test loading sample data."""
        data = load_input_data('sample')
        
        assert isinstance(data, dict)
        assert 'cylinders' in data
        assert 'displacement' in data
        assert 'horsepower' in data
        assert 'weight' in data
        assert 'acceleration' in data
        assert 'model_year' in data
        assert 'origin' in data
    
    def test_load_json_string(self):
        """Test loading JSON string."""
        json_string = '{"cylinders": 4, "displacement": 120.0, "horsepower": 88.0, "weight": 3000.0, "acceleration": 15.0, "model_year": 75, "origin": 1}'
        data = load_input_data(json_string)
        
        assert isinstance(data, dict)
        assert data['cylinders'] == 4
        assert data['displacement'] == 120.0
    
    def test_load_invalid_json_string(self):
        """Test loading invalid JSON string."""
        invalid_json = '{"cylinders": 4, "displacement": 120.0'  # Incomplete JSON
        
        with pytest.raises(ValueError, match="Input must be a valid JSON string"):
            load_input_data(invalid_json)
    
    def test_load_json_file(self):
        """Test loading JSON file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(get_sample_data(), f)
            json_file = f.name
        
        try:
            data = load_input_data(json_file)
            assert isinstance(data, dict)
            assert 'cylinders' in data
        finally:
            Path(json_file).unlink()
    
    def test_load_csv_file(self):
        """Test loading CSV file."""
        sample_data = get_sample_data()
        df = pd.DataFrame([sample_data])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            df.to_csv(f.name, index=False)
            csv_file = f.name
        
        try:
            data = load_input_data(csv_file)
            assert isinstance(data, pd.DataFrame)
            assert data.shape[0] == 1
            assert 'cylinders' in data.columns
        finally:
            Path(csv_file).unlink()

class TestPredictionIntegration:
    """Integration tests for prediction workflow."""
    
    def test_full_prediction_workflow(self):
        """Test complete prediction workflow."""
        with tempfile.TemporaryDirectory() as temp_dir:
            artifacts_dir = Path(temp_dir) / "artifacts"
            
            # Create a simple training setup
            sample_data = pd.DataFrame({
                'cylinders': [4, 6, 8, 4, 6],
                'displacement': [120.0, 200.0, 350.0, 110.0, 180.0],
                'horsepower': [88.0, 120.0, 200.0, 85.0, 110.0],
                'weight': [3000.0, 3500.0, 4000.0, 2800.0, 3200.0],
                'acceleration': [15.0, 12.0, 10.0, 16.0, 13.0],
                'model_year': [75, 76, 77, 78, 79],
                'origin': [1, 2, 1, 3, 2]
            })
            
            # Create and fit pipeline
            pipeline = FeaturePipeline()
            pipeline.fit(sample_data)
            pipeline.save(str(artifacts_dir / "feature_pipeline.pkl"))
            
            # Create and fit model
            from sklearn.linear_model import LinearRegression
            X_transformed = pipeline.transform(sample_data)
            y = np.array([25.0, 20.0, 15.0, 28.0, 22.0])
            
            model = LinearRegression()
            model.fit(X_transformed, y)
            joblib.dump(model, artifacts_dir / "linear_regression.pkl")
            
            # Create metrics
            metrics = {
                'linear_regression': {
                    'test': {'r2': 0.85, 'mae': 2.1, 'rmse': 2.8},
                    'validation': {'r2': 0.83, 'mae': 2.2, 'rmse': 2.9}
                }
            }
            
            with open(artifacts_dir / "metrics.json", 'w') as f:
                json.dump(metrics, f)
            
            # Test prediction
            predictor = MPGPredictor(artifacts_dir=str(artifacts_dir))
            input_data = get_sample_data()
            result = predictor.predict(input_data)
            
            assert 'prediction' in result
            assert 'model_used' in result
            assert isinstance(result['prediction'], float)
            assert result['model_used'] == 'linear_regression'
    
    def test_prediction_reproducibility(self):
        """Test that predictions are reproducible."""
        with tempfile.TemporaryDirectory() as temp_dir:
            artifacts_dir = Path(temp_dir) / "artifacts"
            
            # Create simple model artifacts
            sample_data = pd.DataFrame({
                'cylinders': [4, 6, 8],
                'displacement': [120.0, 200.0, 350.0],
                'horsepower': [88.0, 120.0, 200.0],
                'weight': [3000.0, 3500.0, 4000.0],
                'acceleration': [15.0, 12.0, 10.0],
                'model_year': [75, 76, 77],
                'origin': [1, 2, 1]
            })
            
            pipeline = FeaturePipeline()
            pipeline.fit(sample_data)
            pipeline.save(str(artifacts_dir / "feature_pipeline.pkl"))
            
            from sklearn.linear_model import LinearRegression
            X_transformed = pipeline.transform(sample_data)
            y = np.array([25.0, 20.0, 15.0])
            
            model = LinearRegression()
            model.fit(X_transformed, y)
            joblib.dump(model, artifacts_dir / "linear_regression.pkl")
            
            # Create metrics
            metrics = {'linear_regression': {'test': {'r2': 0.85, 'mae': 2.1, 'rmse': 2.8}}}
            with open(artifacts_dir / "metrics.json", 'w') as f:
                json.dump(metrics, f)
            
            # Make multiple predictions
            predictor = MPGPredictor(artifacts_dir=str(artifacts_dir))
            input_data = get_sample_data()
            
            prediction1 = predictor.predict(input_data)
            prediction2 = predictor.predict(input_data)
            
            # Predictions should be identical
            assert prediction1['prediction'] == prediction2['prediction']
            assert prediction1['model_used'] == prediction2['model_used']

