.PHONY: all test
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

all:
	$(PY) -m src.data.tournaments
	$(PY) -m src.features.expected_points
	$(PY) -m src.optimization.solvers
	$(PY) -m src.evaluation.season_2025

test:
	$(PY) -m pytest tests
