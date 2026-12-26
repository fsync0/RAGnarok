UV ?= uv
ARGS ?=

.PHONY: install run debug clean lint lint-strict

install:
	$(UV) sync

run:
	$(UV) run python -m src $(or $(ARGS),--help)

debug:
	$(UV) run python -m pdb -m src $(ARGS)

clean:
	find src tests -type d -name '__pycache__' -prune -exec rm -rf -- {} +
	find src tests -type f -name '*.py[co]' -delete
	rm -rf -- __pycache__ .mypy_cache .pytest_cache

lint:
	$(UV) run flake8 .
	$(UV) run mypy

lint-strict:
	$(UV) run flake8 .
	$(UV) run mypy --strict
