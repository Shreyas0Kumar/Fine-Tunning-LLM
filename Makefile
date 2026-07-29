# ORACC-Assist — common workflows.
# Windows users: run these targets' commands directly, or use `make` via Git Bash / WSL.

PY ?= python

.PHONY: help install dev data index index-qdrant train eval-translation eval-retrieval app \
        infra-up infra-down test lint clean

help:
	@echo "install      Install runtime dependencies"
	@echo "dev          Install dev/test dependencies"
	@echo "data         Build datasets from VRT (data_prep.build_dataset)"
	@echo "index        Build the FAISS retrieval index (app.rag_build)"
	@echo "index-qdrant Ingest the corpus into a running Qdrant service"
	@echo "train        Fine-tune a LoRA adapter (train.finetune_lora)"
	@echo "eval-*       Run the evaluation harness"
	@echo "app          Launch the Gradio chatbot (+ Prometheus metrics on :9108)"
	@echo "infra-up     Start Qdrant + Prometheus + Grafana (docker compose)"
	@echo "infra-down   Stop the infra stack"
	@echo "test         Run the unit tests"
	@echo "lint         Run ruff"

install:
	$(PY) -m pip install -r requirements.txt

dev:
	$(PY) -m pip install -r requirements-dev.txt

data:
	$(PY) -m data_prep.build_dataset --vrt-dir oracc_files --out-dir data

index:
	$(PY) -m app.rag_build

index-qdrant:
	$(PY) -m app.rag_build --backend qdrant

infra-up:
	docker compose up -d qdrant prometheus grafana

infra-down:
	docker compose down

train:
	$(PY) -m train.finetune_lora

eval-translation:
	$(PY) -m eval.evaluate generation --task translation --adapter outputs/oracc-lora --compare

eval-retrieval:
	$(PY) -m eval.evaluate retrieval --limit 300

app:
	$(PY) -m app.demo

test:
	$(PY) -m pytest

lint:
	ruff check data_prep eval train tests

clean:
	rm -rf data results outputs .pytest_cache .ruff_cache
