.PHONY: install test format format-check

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
