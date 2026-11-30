.PHONY: install test download check ingest eval-retrieval eval-answers eval-ragas eval serve

install:
	pip install -r requirements-dev.txt

test:
	pytest -q

download:
	python -m rag download

check: download
	python -m rag check

ingest: download
	python -m rag ingest

eval-retrieval: download
	python -m rag eval-retrieval

eval-answers: ingest
	python -m rag eval-answers

eval-ragas:
	python -m rag eval-ragas

eval: check eval-retrieval eval-answers

serve:
	python -m rag serve
