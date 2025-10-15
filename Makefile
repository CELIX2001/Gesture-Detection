.PHONY: help venv install dev collect build-dataset train metrics demo up down clean test lint format type-check

# Default target
help:
	@echo "Available targets:"
	@echo "  venv          - Create virtual environment"
	@echo "  install       - Install dependencies"
	@echo "  dev           - Run development servers (API + UI)"
	@echo "  collect       - Open webcam data collector"
	@echo "  build-dataset - Build dataset from collected frames"
	@echo "  train         - Train classifier (use CLF=svm|lgbm|mlp)"
	@echo "  metrics       - Generate training metrics and plots"
	@echo "  demo          - Run OpenCV demo with overlay"
	@echo "  up            - Start Docker services"
	@echo "  down          - Stop Docker services"
	@echo "  test          - Run tests"
	@echo "  lint          - Run linting"
	@echo "  format        - Format code"
	@echo "  type-check    - Run type checking"
	@echo "  clean         - Clean up temporary files"

# Environment setup
venv:
	python -m venv .venv
	@echo "Virtual environment created. Activate with: source .venv/bin/activate"

install:
	pip install -e .
	pip install -e ".[dev]"

# Development
dev:
	@echo "Starting development servers..."
	@echo "API will be available at http://localhost:8000"
	@echo "UI will be available at http://localhost:8501"
	uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload &
	streamlit run app/ui/app.py --server.port 8501 --server.address 0.0.0.0

# Data collection and training
collect:
	python app/training/collect.py

build-dataset:
	python app/training/build_dataset.py

train:
	@if [ -z "$(CLF)" ]; then \
		echo "Usage: make train CLF=svm|lgbm|mlp"; \
		exit 1; \
	fi
	python app/training/train_clf.py --clf $(CLF)

metrics:
	python app/training/metrics.py

# Demo and UI
demo:
	python app/webcam/demo.py

# Docker
up:
	docker-compose up -d

down:
	docker-compose down

# Quality checks
test:
	pytest

lint:
	ruff check app tests

format:
	black app tests
	ruff check --fix app tests

type-check:
	mypy app

# Cleanup
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov
	rm -rf .mypy_cache
	rm -rf .ruff_cache


