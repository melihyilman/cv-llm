.PHONY: setup dataset train eval test serve docker-build

PYTHON := .venv/bin/python

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e .

dataset:
	$(PYTHON) -m src.dataset

train:
	$(PYTHON) -m src.train_lora

eval:
	$(PYTHON) -m src.eval

test:
	.venv/bin/pytest -v

serve:
	.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 7860

docker-build:
	docker build -t melih-cv-llm .
