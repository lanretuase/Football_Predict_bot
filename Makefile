.PHONY: help install test lint format clean docker-build docker-run train predict

help:
	@echo "Football Predict Bot - Available commands:"
	@echo ""
	@echo "  make install       - Install dependencies"
	@echo "  make test          - Run tests"
	@echo "  make lint          - Run linting"
	@echo "  make format        - Format code"
	@echo "  make clean         - Clean temporary files"
	@echo "  make train         - Train all models"
	@echo "  make predict       - Run predictions"
	@echo "  make docker-build  - Build Docker image"
	@echo "  make docker-run    - Run Docker container"
	@echo ""

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install pytest pytest-cov black flake8 mypy

test:
	pytest tests/ -v --cov=. --cov-report=html

lint:
	flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

format:
	black .

type-check:
	mypy . --ignore-missing-imports

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.log" -delete
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .coverage
	rm -rf *.egg-info
	rm -rf build dist

train:
	python train_all_models.py

predict:
	python run_predictions.py --system all

predict-btts:
	python run_predictions.py --system btts

predict-dc:
	python run_predictions.py --system double_chance

predict-eo:
	python run_predictions.py --system even_odd

docker-build:
	docker build -t football-predict:latest .

docker-run:
	docker-compose up -d

docker-stop:
	docker-compose down

docker-logs:
	docker-compose logs -f football-predict

setup-env:
	cp .env.example .env
	@echo "Please edit .env file with your API keys"

init-db:
	python -c "from core.database import init_database; init_database()"

all: clean install test
