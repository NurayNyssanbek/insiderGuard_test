.PHONY: install test lint demo build run serve

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

# Synthetic data end to end, no CERT download needed
demo:
	insiderguard demo-data
	insiderguard --dataset demo build
	insiderguard --dataset demo run
	insiderguard --dataset demo serve

build:
	insiderguard build

run:
	insiderguard run

serve:
	insiderguard serve
