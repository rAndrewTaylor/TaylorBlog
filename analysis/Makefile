.PHONY: help install ingest build studies test lint clean

PY ?= uv run

help:
	@echo "install  - create venv and install deps (uv)"
	@echo "ingest   - fetch all sources into data/raw/<source>/<fetch_date>/ (NEEDS NETWORK EGRESS)"
	@echo "build    - rebuild data/warehouse.duckdb from the raw snapshots"
	@echo "studies  - run studies 1-6 against the warehouse"
	@echo "test     - unit tests (offline; synthetic ground truth + committed fixtures)"

install:
	uv sync --extra dev --extra figures

ingest:
	$(PY) python -m cyclospora.ingest.run --all

build:
	$(PY) python -m cyclospora.warehouse --rebuild

studies:
	$(PY) python -m cyclospora.studies.run --all

test:
	$(PY) pytest -q

lint:
	$(PY) ruff check cyclospora tests

clean:
	rm -f data/warehouse.duckdb
