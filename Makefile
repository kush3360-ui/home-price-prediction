PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: setup data stats train screen test app all clean

setup:            ## create a virtual environment and install dependencies
	python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements.txt

data:             ## extract 3 counties -> validate -> DuckDB features (Parquet)
	$(PY) -m hpp.ingest
	$(PY) -m hpp.validate
	$(PY) -m hpp.features

stats: data       ## hypothesis tests + OLS -> reports/stats_summary.md
	$(PY) -m hpp.stats_analysis

train: data       ## cross-validate, tune, explain -> models/ + reports/model_report.md
	$(PY) -m hpp.train

screen:           ## score active listings -> reports/listing_screen.csv
	$(PY) -m hpp.score_listings

test:
	$(PY) -m pytest -q

app:
	$(PY) -m streamlit run app/streamlit_app.py

all: stats train screen test

clean:
	rm -rf data/interim data/processed
