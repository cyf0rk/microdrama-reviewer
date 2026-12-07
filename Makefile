# --project keeps the working directory at the repo root, where data/ and runs/ live
UV := uv run --project backend

SPLIT ?= dev
SYSTEM ?= naive

.PHONY: install doctor eval test api web e2e

install:
	uv sync --project backend
	cd frontend && pnpm install

doctor:
	$(UV) doctor

eval:
	$(UV) evals --split $(SPLIT) --system $(SYSTEM) $(ARGS)

test:
	uv run --directory backend pytest -q

# run from the repo root so the pipeline's relative cache/ paths resolve here
api:
	$(UV) uvicorn api.main:app --host 127.0.0.1 --port 8000

web:
	cd frontend && pnpm dev --hostname 127.0.0.1 --port 3000

# builds the frontend into .next-e2e and runs it against the real API with a faked review engine
e2e:
	cd frontend && pnpm exec playwright test
