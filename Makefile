.PHONY: help setup-data train-all test test-ml test-backend test-frontend lint run-backend run-frontend benchmark docker-up docker-down

PYTHON ?= .venv/Scripts/python.exe

help:
	@echo "Talent Intelligence Platform — Engineering Targets"
	@echo "  make setup-data     Generate & validate versioned synthetic dataset"
	@echo "  make train-all      Train & register all 4 PyTorch models with MLflow"
	@echo "  make test           Run ML, backend, and frontend test suites"
	@echo "  make lint           Run ruff, mypy, and frontend tsc"
	@echo "  make benchmark      Run local inference & API benchmarks"
	@echo "  make docker-up      Start full Docker Compose stack"

setup-data:
	$(PYTHON) -m ml.datasets.pipeline --output-dir data/processed/synthetic_v1 --seed 42

train-all:
	$(PYTHON) scripts/train_all.py

test-ml:
	$(PYTHON) -m pytest ml/tests -v

test-backend:
	$(PYTHON) -m pytest backend/tests -v

test-frontend:
	cd frontend && npm test

test: test-ml test-backend test-frontend

lint:
	$(PYTHON) -m ruff check backend ml scripts
	$(PYTHON) -m mypy backend/app ml
	cd frontend && npm run lint

benchmark:
	$(PYTHON) scripts/benchmark_inference.py

run-backend:
	$(PYTHON) -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

run-frontend:
	cd frontend && npm run dev

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
