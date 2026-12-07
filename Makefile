# --project keeps the working directory at the repo root, where data/ and runs/ live
UV := uv run --project backend

SPLIT ?= dev
SYSTEM ?= random

.PHONY: install eval test

install:
	uv sync --project backend

eval:
	$(UV) evals --split $(SPLIT) --system $(SYSTEM) $(ARGS)

test:
	uv run --directory backend pytest -q
