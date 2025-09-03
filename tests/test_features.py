"""
Unit tests for feature engineering pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import joblib

from ml_explorer.features import FeaturePipeline, FeatureEngineer
from ml_explorer.data_utils import get_feature_columns, get_sample_data

class TestFeaturePipeline:
    """Test cases for FeaturePipeline class."""
    
    def setup_method(self):
        """Set up test data."""
        # Create sample data
        self.sample_data = pd.DataFrame({
            'cylinders': [4, 6, 8, 4, 6],
            'displacement': [120.0, 200.0, 350.0, 110.0, 180.0],
            'horsepower': [88.0, 120.0, 200.0, 85.0, 110.0],
            'weight': [3000.0, 3500.0, 4000.0, 2800.0, 3200.0],
            'acceleration': [15.0, 12.0, 10.0, 16.0, 13.0],
            'model_year': [75, 76, 77, 78, 79],
            'origin': [1, 2, 1, 3, 2]
        })
        
        # Create data with missing values
        self.data_with_missing = pd.DataFrame({
            'cylinders': [4, 6, np.nan, 4, 6],
            'displacement': [120.0, np.nan, 350.0, 110.0, 180.0],
            'horsepower': [88.0, 120.0, 200.0, np.nan, 110.0],
            'weight': [3000.0, 3500.0, 4000.0, 2800.0, 3200.0],
            'acceleration': [15.0, 12.0, 10.0, 16.0, 13.0],
            'model_year': [75, 76, 77, 78, 79],
            'origin': [1, np.nan, 1, 3, 2]
        })
    
    def test_feature_pipeline_initialization(self):
        """Test FeaturePipeline initialization."""
        pipeline = FeaturePipeline()
        assert pipeline.pipeline is None
        assert pipeline.feature_names_ is None
    
    def test_feature_pipeline_fit(self):
        """Test FeaturePipeline fitting."""
        pipeline = FeaturePipeline()
        
        # Fit the pipeline
        pipeline.fit(self.sample_data)
        
        # Check that pipeline was created and fitted
        assert pipeline.pipeline is not None
        assert pipeline.feature_names_ is not None
        assert len(pipeline.feature_names_) > 0
    
    def test_feature_pipeline_transform(self):
        """Test FeaturePipeline transformation."""
        pipeline = FeaturePipeline()
        
        # Fit the pipeline
        pipeline.fit(self.sample_data)
        
        # Transform data
        transformed = pipeline.transform(self.sample_data)
        
        # Check output
        assert isinstance(transformed, np.ndarray)
        assert transformed.shape[0] == self.sample_data.shape[0]
        assert transformed.shape[1] > 0
    
    def test_feature_pipeline_fit_transform(self):
        """Test FeaturePipeline fit_transform method."""
        pipeline = FeaturePipeline()
        
        # Fit and transform in one step
        transformed = pipeline.fit_transform(self.sample_data)
        
        # Check output
        assert isinstance(transformed, np.ndarray)
        assert transformed.shape[0] == self.sample_data.shape[0]
        assert transformed.shape[1] > 0
        
        # Check that pipeline was fitted
        assert pipeline.pipeline is not None
        assert pipeline.feature_names_ is not None
    
    def test_feature_pipeline_with_missing_values(self):
        """Test FeaturePipeline with missing values."""
        pipeline = FeaturePipeline()
        
        # Fit and transform data with missing values
        transformed = pipeline.fit_transform(self.data_with_missing)
        
        # Check that no NaN values in output
        assert not np.isnan(transformed).any()
        assert transformed.shape[0] == self.data_with_missing.shape[0]
    
    def test_feature_pipeline_save_load(self):
        """Test FeaturePipeline save and load functionality."""
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline_path = Path(temp_dir) / "pipeline.pkl"
            
            # Create and fit pipeline
            pipeline = FeaturePipeline(save_path=str(pipeline_path))
            pipeline.fit(self.sample_data)
            
            # Check that file was saved
            assert pipeline_path.exists()
            
            # Load pipeline
            loaded_pipeline = FeaturePipeline()
            loaded_pipeline.load(str(pipeline_path))
            
            # Check that loaded pipeline works
            original_transformed = pipeline.transform(self.sample_data)
            loaded_transformed = loaded_pipeline.transform(self.sample_data)
            
            np.testing.assert_array_almost_equal(original_transformed, loaded_transformed)
    
    def test_feature_pipeline_get_feature_names(self):
        """Test getting feature names."""
        pipeline = FeaturePipeline()
        pipeline.fit(self.sample_data)
        
        feature_names = pipeline.get_feature_names()
        
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        assert all(isinstance(name, str) for name in feature_names)
    
    def test_feature_pipeline_transform_before_fit(self):
        """Test that transform fails before fitting."""
        pipeline = FeaturePipeline()
        
        with pytest.raises(ValueError, match="Pipeline must be fitted before transforming"):
            pipeline.transform(self.sample_data)
    
    def test_feature_pipeline_get_feature_names_before_fit(self):
        """Test that get_feature_names fails before fitting."""
        pipeline = FeaturePipeline()
        
        with pytest.raises(ValueError, match="Pipeline must be fitted before getting feature names"):
            pipeline.get_feature_names()

class TestFeatureEngineer:
    """Test cases for FeatureEngineer class."""
    
    def setup_method(self):
        """Set up test data."""
        self.sample_data = pd.DataFrame({
            'cylinders': [4, 6, 8, 4, 6],
            'displacement': [120.0, 200.0, 350.0, 110.0, 180.0],
            'horsepower': [88.0, 120.0, 200.0, 85.0, 110.0],
            'weight': [3000.0, 3500.0, 4000.0, 2800.0, 3200.0],
            'acceleration': [15.0, 12.0, 10.0, 16.0, 13.0],
            'model_year': [75, 76, 77, 78, 79],
            'origin': [1, 2, 1, 3, 2]
        })
    
    def test_create_interaction_features(self):
        """Test creation of interaction features."""
        result = FeatureEngineer.create_interaction_features(self.sample_data)
        
        # Check that new features were added
        assert 'power_to_weight' in result.columns
        assert 'displacement_per_cylinder' in result.columns
        assert 'weight_per_cylinder' in result.columns
        assert 'hp_per_displacement' in result.columns
        
        # Check that original features are preserved
        for col in self.sample_data.columns:
            assert col in result.columns
        
        # Check that interaction features have reasonable values
        assert (result['power_to_weight'] > 0).all()
        assert (result['displacement_per_cylinder'] > 0).all()
        assert (result['weight_per_cylinder'] > 0).all()
        assert (result['hp_per_displacement'] > 0).all()
    
    def test_create_polynomial_features(self):
        """Test creation of polynomial features."""
        result = FeatureEngineer.create_polynomial_features(self.sample_data, degree=2)
        
        # Check that polynomial features were added
        assert len(result.columns) > len(self.sample_data.columns)
        
        # Check that original features are preserved
        for col in self.sample_data.columns:
            assert col in result.columns
        
        # Check that some polynomial features exist
        polynomial_features = [col for col in result.columns if '^' in col or 'x' in col]
        assert len(polynomial_features) > 0
    
    def test_handle_missing_values_median(self):
        """Test missing value handling with median strategy."""
        data_with_missing = self.sample_data.copy()
        data_with_missing.loc[0, 'horsepower'] = np.nan
        data_with_missing.loc[1, 'weight'] = np.nan
        
        result = FeatureEngineer.handle_missing_values(data_with_missing, strategy='median')
        
        # Check that no missing values remain
        assert not result.isnull().any().any()
        
        # Check that original data is preserved where no missing values
        for col in self.sample_data.columns:
            if col not in ['horsepower', 'weight']:
                pd.testing.assert_series_equal(
                    self.sample_data[col], result[col], check_names=False
                )
    
    def test_handle_missing_values_mean(self):
        """Test missing value handling with mean strategy."""
        data_with_missing = self.sample_data.copy()
        data_with_missing.loc[0, 'horsepower'] = np.nan
        
        result = FeatureEngineer.handle_missing_values(data_with_missing, strategy='mean')
        
        # Check that no missing values remain
        assert not result.isnull().any().any()
        
        # Check that imputed value is close to mean
        expected_mean = self.sample_data['horsepower'].mean()
        assert abs(result.loc[0, 'horsepower'] - expected_mean) < 1e-10
    
    def test_detect_outliers_iqr(self):
        """Test outlier detection using IQR method."""
        result = FeatureEngineer.detect_outliers(self.sample_data, method='iqr')
        
        # Check that outlier columns were added
        outlier_columns = [col for col in result.columns if col.endswith('_outlier')]
        assert len(outlier_columns) > 0
        
        # Check that outlier columns are boolean
        for col in outlier_columns:
            assert result[col].dtype == bool
    
    def test_detect_outliers_zscore(self):
        """Test outlier detection using z-score method."""
        result = FeatureEngineer.detect_outliers(self.sample_data, method='zscore')
        
        # Check that outlier columns were added
        outlier_columns = [col for col in result.columns if col.endswith('_outlier')]
        assert len(outlier_columns) > 0
        
        # Check that outlier columns are boolean
        for col in outlier_columns:
            assert result[col].dtype == bool

class TestFeaturePipelineIntegration:
    """Integration tests for feature pipeline."""
    
    def test_full_pipeline_workflow(self):
        """Test complete feature pipeline workflow."""
        # Create sample data
        sample_data = pd.DataFrame({
            'cylinders': [4, 6, 8, 4, 6],
            'displacement': [120.0, 200.0, 350.0, 110.0, 180.0],
            'horsepower': [88.0, 120.0, 200.0, 85.0, 110.0],
            'weight': [3000.0, 3500.0, 4000.0, 2800.0, 3200.0],
            'acceleration': [15.0, 12.0, 10.0, 16.0, 13.0],
            'model_year': [75, 76, 77, 78, 79],
            'origin': [1, 2, 1, 3, 2]
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline_path = Path(temp_dir) / "pipeline.pkl"
            
            # Create and fit pipeline
            pipeline = FeaturePipeline(save_path=str(pipeline_path))
            transformed = pipeline.fit_transform(sample_data)
            
            # Check output
            assert isinstance(transformed, np.ndarray)
            assert transformed.shape[0] == sample_data.shape[0]
            assert not np.isnan(transformed).any()
            
            # Test save and load
            assert pipeline_path.exists()
            
            # Load and test
            loaded_pipeline = FeaturePipeline()
            loaded_pipeline.load(str(pipeline_path))
            
            loaded_transformed = loaded_pipeline.transform(sample_data)
            np.testing.assert_array_almost_equal(transformed, loaded_transformed)
    
    def test_pipeline_with_real_data_structure(self):
        """Test pipeline with data structure matching real Auto MPG dataset."""
        # Get feature columns from data utils
        feature_columns = get_feature_columns()
        
        # Create data with correct structure
        data = pd.DataFrame({
            col: np.random.rand(10) for col in feature_columns
        })
        
        # Add some missing values
        data.loc[0, 'horsepower'] = np.nan
        data.loc[1, 'weight'] = np.nan
        
        # Test pipeline
        pipeline = FeaturePipeline()
        transformed = pipeline.fit_transform(data)
        
        # Check output
        assert isinstance(transformed, np.ndarray)
        assert transformed.shape[0] == data.shape[0]
        assert not np.isnan(transformed).any()
        assert transformed.shape[1] > 0

