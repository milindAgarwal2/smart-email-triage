.PHONY: install test lint format decisions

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
