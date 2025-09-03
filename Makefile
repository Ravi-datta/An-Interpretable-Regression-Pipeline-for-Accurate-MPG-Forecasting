.PHONY: help install train eval predict test clean lint format

# Default target
help:
	@echo "ML Explorer: AutoMPG - Available Commands"
	@echo "=========================================="
	@echo "install    - Install dependencies"
	@echo "train      - Train models and save artifacts"
	@echo "eval       - Evaluate models and generate reports"
	@echo "predict    - Make predictions (use SAMPLE=json_or_csv)"
	@echo "test       - Run test suite"
	@echo "lint       - Run code linting"
	@echo "format     - Format code with black and isort"
	@echo "clean      - Clean generated files"
	@echo "notebooks  - Launch Jupyter notebooks"

# Install dependencies
install:
	pip install -r requirements.txt

# Train models
train:
	python -m ml_explorer.train

# Evaluate models
eval:
	python -m ml_explorer.train --eval-only

# Make predictions
predict:
	@if [ -z "$(SAMPLE)" ]; then \
		echo "Error: SAMPLE parameter required"; \
		echo "Usage: make predict SAMPLE='{\"cylinders\": 4, ...}'"; \
		echo "   or: make predict SAMPLE=sample.csv"; \
		exit 1; \
	fi
	python -m ml_explorer.predict --input "$(SAMPLE)"

# Run tests
test:
	pytest tests/ -v --cov=ml_explorer --cov-report=html

# Code quality
lint:
	flake8 ml_explorer/ tests/
	black --check ml_explorer/ tests/

format:
	black ml_explorer/ tests/
	isort ml_explorer/ tests/

# Clean generated files
clean:
	rm -rf artifacts/
	rm -rf __pycache__/
	rm -rf ml_explorer/__pycache__/
	rm -rf tests/__pycache__/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	find . -name "*.pyc" -delete

# Launch notebooks
notebooks:
	jupyter notebook notebooks/

# Development setup
dev-setup: install format
	@echo "Development environment ready!"

# Full pipeline
pipeline: clean install train test
	@echo "Full pipeline completed successfully!"

