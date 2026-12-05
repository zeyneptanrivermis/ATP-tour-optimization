.PHONY: all test scaling
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

all:
	$(PY) -m src.data.tournaments
	$(PY) -m src.features.expected_points
	$(PY) -m src.optimization.solvers
	$(PY) -m src.evaluation.season_2025
	$(PY) -m src.evaluation.experiments
	$(PY) -m src.visualization.figures

# synthetic scaling experiment, about 35 minutes; times depend on the machine
scaling:
	$(PY) -m src.evaluation.scaling
	$(PY) -m src.visualization.figures

test:
	$(PY) -m pytest tests
