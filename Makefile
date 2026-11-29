.PHONY: install test lint format decisions check-data

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

decisions:
	python scripts/export_decisions.py

check-data:
	python eval/check_dataset.py
