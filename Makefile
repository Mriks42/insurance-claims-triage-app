.PHONY: help install train train-fast model-card leakage-audit test test-ml lint format typecheck

help:
	@echo "make install     install Python dependencies (uv)"
	@echo "make train       train the fraud model, write ml/artifacts/<version>/ and docs/MODEL_CARD.md"
	@echo "make train-fast  quick end-to-end dry run (temp dir only)"
	@echo "make model-card  re-render docs/MODEL_CARD.md from ml/artifacts/LATEST"
	@echo "make leakage-audit  rerun the PolicyNumber / related-claims leakage audit (docs/LEAKAGE_AUDIT.md)"
	@echo "make test        run all Python tests"
	@echo "make lint        ruff lint + format check; make typecheck runs mypy"

install:
	uv sync

train:
	uv run python -m ml.train

train-fast:
	uv run python -m ml.train --fast --no-mlflow

model-card:
	uv run python -m ml.report

leakage-audit:
	uv run python -m ml.leakage

test:
	uv run pytest -q

test-ml:
	uv run pytest -q ml/tests packages/model_runtime/tests

lint:
	uv run ruff check ml packages
	uv run ruff format --check ml packages

format:
	uv run ruff format ml packages
	uv run ruff check --fix ml packages

typecheck:
	uv run mypy ml packages/model_runtime/src
