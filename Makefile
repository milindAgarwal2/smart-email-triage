.PHONY: install test lint format decisions check-data gen-plan gen-data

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

gen-plan:
	python eval/generate_synthetic.py plan

gen-data:
	python eval/generate_synthetic.py generate
