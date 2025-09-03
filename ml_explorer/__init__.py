"""
ML Explorer: AutoMPG

A complete machine learning project for predicting automobile fuel efficiency.
"""

__version__ = "1.0.0"
__author__ = "ML Engineer"
__email__ = "ml.engineer@example.com"

from .features import FeaturePipeline
from .data_utils import load_data, download_dataset

__all__ = ["FeaturePipeline", "load_data", "download_dataset"]

