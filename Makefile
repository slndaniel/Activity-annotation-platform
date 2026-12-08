.PHONY: install test format format-check preprocess features train mlflow-ui db-up ingest prelabel api up down annotate retrain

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

db-up:
	docker compose up -d --wait mysql

ingest:
	python -m src.ingest

prelabel:
	python -m src.prelabel

api:
	uvicorn src.api:app --reload

up:
	docker compose up -d --build --wait

down:
	docker compose down

annotate:
	python -m src.annotator $(ARGS)

retrain:
	python -m src.retrain
