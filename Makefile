.PHONY: all test train experiments report
all: test experiments report

test:
	python3 -m pytest -q

train:
	python3 experiments/train_models.py

experiments:
	python3 experiments/run_all.py

report:
	python3 scripts/report.py
