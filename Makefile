# Shortcuts for the commands in README.md and CONTRIBUTING.md (Linux, macOS).
# Uses the active virtual environment, or .venv when none is active.

SHELL := bash

PYTHON ?= python3
VENV   ?= $(or $(VIRTUAL_ENV),.venv)
PY     := $(VENV)/bin/python
PY_SRC := backend/ research/ migrations/ tests/ scripts/

.DEFAULT_GOAL := help
.PHONY: help install dev-api dev-web samples test lint format types migrate-check build check up down clean

help: ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install: ## Create .venv if missing, install Python and npm packages, copy .env if missing
	test -x $(PY) || $(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -r requirements.txt
	npm ci
	test -f .env || cp .env.example .env

dev-api: ## Run the API on http://localhost:8000 with reload
	$(PY) -m uvicorn backend.main:app --reload

dev-web: ## Run the web interface on http://localhost:3000
	npm run dev

samples: ## Upload the sample documents to the running API
	$(PY) scripts/load_samples.py

test: ## Run the backend, research and frontend tests
	$(PY) -m pytest
	$(PY) -m pytest tests/ --no-cov
	npm test

lint: ## Check style: Ruff rules and format, ESLint
	$(PY) -m ruff check $(PY_SRC)
	$(PY) -m ruff format --check $(PY_SRC)
	npm run lint

format: ## Rewrite Python files to the Ruff format
	$(PY) -m ruff format $(PY_SRC)

types: ## Check types: mypy and TypeScript
	$(PY) -m mypy backend/core backend/api backend/repositories --ignore-missing-imports --no-strict-optional --follow-imports=silent
	npm run type-check

migrate-check: ## Check that the migrations match the models, on a new temporary database
	export DATABASE_URL="sqlite+aiosqlite:///$$(mktemp -d)/check.db" && \
	$(PY) -m alembic upgrade head && $(PY) -m alembic check

build: ## Build the web interface into dist/
	npm run build

check: lint types test migrate-check build ## Run every check above before a pull request

up: ## Start the development stack with Docker
	docker compose up

down: ## Stop the Docker stack and keep its data
	docker compose down

clean: ## Delete build output and test caches only
	rm -rf dist htmlcov .pytest_cache .ruff_cache .mypy_cache
	rm -f .coverage coverage.xml
