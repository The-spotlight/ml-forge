.PHONY: install run test lint clean

install:
	pip install -r requirements.txt

run:
	python -m src.pipeline --data data/raw/train.csv --target target --name experiment

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/

clean:
	rm -rf models/*.joblib reports/*.json reports/*.txt __pycache__ .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
