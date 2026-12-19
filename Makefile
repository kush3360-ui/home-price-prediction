PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: setup data stats train test app all clean

setup:            ## create a virtual environment and install dependencies
	python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements.txt

data:             ## ingest -> validate -> DuckDB features (Parquet)
	$(PY) -m hpp.ingest
	$(PY) -m hpp.validate
	$(PY) -m hpp.features

stats: data       ## hypothesis tests + OLS -> reports/stats_summary.md
	$(PY) -m hpp.stats_analysis

train: data       ## cross-validate, tune, explain -> models/ + reports/model_report.md
	$(PY) -m hpp.train

test:
	$(PY) -m pytest -q

app:
	$(PY) -m streamlit run app/streamlit_app.py

all: stats train test

clean:
	rm -rf data/interim data/processed
