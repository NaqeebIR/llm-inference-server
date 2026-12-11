.PHONY: install test lint run run-tiny run-sim bench-naive bench-batched plot up down

install:            ## install with model + dev extras
	pip install -e ".[model,dev,bench]"

test:
	pytest -q

lint:
	ruff check .

run:                ## real model (LLMS_MODEL_ID, default Qwen2.5-0.5B-Instruct)
	uvicorn llmserve.main:app --host 0.0.0.0 --port 8000

run-tiny:           ## tiny random model, no download, any CPU
	python scripts/make_tiny_model.py ./tiny-model
	LLMS_MODEL_ID=./tiny-model uvicorn llmserve.main:app --port 8000

run-sim:            ## no model at all: GPU-like simulator
	LLMS_BACKEND=simulated uvicorn llmserve.main:app --port 8000

bench-naive:        ## start the server with LLMS_MAX_BATCH_SIZE=1 first
	python benchmarks/load_test.py --label naive --out results/naive.json

bench-batched:
	python benchmarks/load_test.py --label batched --out results/batched.json

plot:
	python benchmarks/plot.py results/naive.json results/batched.json -o results/benchmark.png

up:
	docker compose up --build -d

down:
	docker compose down
