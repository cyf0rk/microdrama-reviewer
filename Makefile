.PHONY: install test

install:
	uv sync --project backend

test:
	uv run --directory backend pytest -q
