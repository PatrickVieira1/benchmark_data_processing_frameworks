install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

run-pandas:
	python -m benchmark.pandas_benchmark

run-polars:
	python -m benchmark.polars_benchmark
