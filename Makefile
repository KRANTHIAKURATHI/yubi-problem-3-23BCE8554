.PHONY: run test benchmark

run: test benchmark

test:
	python -m pytest -q

benchmark:
	python -m src.main --steps 10000
