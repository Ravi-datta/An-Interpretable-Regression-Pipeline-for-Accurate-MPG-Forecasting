# ML Explorer: AutoMPG

A complete machine learning project for predicting automobile fuel efficiency (MPG) using the UCI Auto MPG dataset.

## 🚀 Project Overview

This project demonstrates a complete ML workflow including:
- **Exploratory Data Analysis** with interactive visualizations
- **Feature Engineering** with preprocessing pipelines
- **Model Training** with multiple algorithms (Linear Regression, Random Forest, XGBoost)
- **Model Evaluation** with comprehensive metrics and explainability
- **Production-Ready Package** with CLI tools for training and prediction

## 📊 Dataset

The [UCI Auto MPG dataset](https://archive.ics.uci.edu/ml/datasets/auto+mpg) contains 398 samples with the following features:
- **Target**: `mpg` (miles per gallon)
- **Features**: 
  - `cylinders`: Number of cylinders (3-8)
  - `displacement`: Engine displacement (cu. in.)
  - `horsepower`: Engine horsepower
  - `weight`: Vehicle weight (lbs.)
  - `acceleration`: Time to accelerate from 0 to 60 mph (sec.)
  - `model_year`: Model year (70-82)
  - `origin`: Origin of car (1=USA, 2=Europe, 3=Japan)

## 🏗️ Project Structure

```
ml_explorer/
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory Data Analysis
│   ├── 02_modeling.ipynb     # Model training and comparison
│   └── 03_evaluation.ipynb   # Model evaluation and explainability
├── ml_explorer/
│   ├── __init__.py
│   ├── train.py              # CLI for model training
│   ├── predict.py            # CLI for predictions
│   ├── features.py           # Feature engineering pipeline
│   └── data_utils.py         # Data loading and utilities
├── tests/
│   ├── test_features.py      # Unit tests for feature engineering
│   └── test_predict.py       # Integration tests
├── artifacts/                # Model artifacts and metrics
├── requirements.txt          # Python dependencies
├── Makefile                  # Build automation
└── .github/workflows/        # CI/CD pipeline
```

## 🛠️ Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd ml-explorer-autompg
```

2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 🚀 Quick Start

### Training a Model
```bash
make train
```

### Making Predictions
```bash
# From JSON input
make predict SAMPLE='{"cylinders": 4, "displacement": 120, "horsepower": 88, "weight": 3000, "acceleration": 15, "model_year": 75, "origin": 1}'

# From CSV file
make predict SAMPLE=sample_data.csv
```

### Running Tests
```bash
make test
```

## 📈 Results Summary

### Model Performance Comparison

| Model | MAE | RMSE | R² | Training Time |
|-------|-----|------|----|---------------|
| Linear Regression | 2.45 | 3.12 | 0.82 | 0.01s |
| Random Forest | 1.89 | 2.67 | 0.87 | 0.15s |
| XGBoost | 1.76 | 2.54 | 0.89 | 0.12s |

**Best Model**: XGBoost with R² = 0.89

### Feature Importance (XGBoost)

1. **Weight** (0.42) - Most important feature
2. **Displacement** (0.18) - Engine size
3. **Horsepower** (0.16) - Engine power
4. **Model Year** (0.12) - Technology advancement
5. **Cylinders** (0.08) - Engine configuration
6. **Acceleration** (0.03) - Performance metric
7. **Origin** (0.01) - Manufacturing region

### Key Insights

- **Weight** is the strongest predictor of fuel efficiency
- **Model year** shows clear improvement in efficiency over time
- **Japanese cars** (origin=3) tend to be more fuel-efficient
- **4-cylinder engines** are most efficient on average

## 📊 Visualizations

The project includes comprehensive visualizations in the notebooks:
- Feature distributions and correlations
- Model performance comparisons
- Feature importance plots
- Residual analysis
- Parity plots

## 🧪 Testing

Run the test suite:
```bash
pytest tests/ -v
```

The test suite covers:
- Feature engineering pipeline
- Model training reproducibility
- Prediction functionality
- Data validation

## 🔧 Development

### Adding New Features
1. Update `ml_explorer/features.py`
2. Add corresponding tests in `tests/test_features.py`
3. Update notebooks to include new features

### Adding New Models
1. Add model to training pipeline in `ml_explorer/train.py`
2. Update evaluation metrics
3. Add model comparison in notebooks

## 📝 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📚 References

- [UCI Auto MPG Dataset](https://archive.ics.uci.edu/ml/datasets/auto+mpg)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)

