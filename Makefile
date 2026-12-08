.PHONY: install test format format-check preprocess features train mlflow-ui db-up ingest prelabel api up down annotate retrain integration

install:
	pip install -r requirements.txt

test:
	coverage run -m pytest tests/unit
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

# Starts the test MySQL, runs the integration tests and always removes the database again, keeping the test result.
integration:
	docker compose -f docker-compose.test.yml up -d --wait
	pytest tests/integration; status=$$?; docker compose -f docker-compose.test.yml down; exit $$status
