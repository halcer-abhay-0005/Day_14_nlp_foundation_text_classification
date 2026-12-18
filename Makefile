PY ?= .venv/bin/python

.PHONY: setup data audit train ablate test all clean

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) scripts/build_dataset.py

audit:
	$(PY) scripts/run_audit.py

train:
	$(PY) scripts/train_evaluate.py

ablate:
	$(PY) scripts/run_ablation.py

test:
	$(PY) -m pytest

all: data audit train ablate test

clean:
	rm -rf .pytest_cache results models .venv
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
