.PHONY: install test lint format decisions check-data gen-plan gen-data eval eval-rules eval-dry calibrate calibrate-dry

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

eval-rules:
	python eval/run_eval.py --rules-only

eval-dry:
	python eval/run_eval.py --dry-run

eval:
	python eval/run_eval.py

calibrate-dry:
	python eval/calibrate_judge.py --dry-run

calibrate:
	python eval/calibrate_judge.py
