.PHONY: install test format format-check preprocess features train mlflow-ui

install:
	pip install -r requirements.txt

test:
	coverage run -m pytest
	coverage report

format:
	ruff format .
	ruff check --fix .

format-check:
	ruff format --check .
	ruff check .

preprocess:
	python -m src.preprocessing

features:
	python -m src.features

train:
	python -m src.training

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db
