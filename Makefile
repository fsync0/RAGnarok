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
	find . \( -path './.git' -o -path './.venv' -o -path './.project' \
		-o -path './.agents' -o -path './.codex' -o -path './.aws' \
		-o -path './data' -o -path './models' \) -prune -o \
		-type d \( -name '__pycache__' -o -name '.mypy_cache' \
		-o -name '.pytest_cache' \) -prune -exec rm -rf -- {} + -o \
		-type f -name '*.py[co]' -exec rm -f -- {} +

lint:
	$(UV) run flake8 .
	$(UV) run mypy

lint-strict:
	$(UV) run flake8 .
	$(UV) run mypy --strict
