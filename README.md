# microdrama-reviewer

Automated reviewer for AI-generated vertical microdrama episodes. It flags issues (character consistency, continuity, visual defects, story, pacing) with timecodes, and an eval harness scores those flags against human strategist notes. Everything runs on local models, so evals cost nothing.

## Layout

```
backend/    Python: review pipeline, eval harness, API
frontend/   Next.js: upload, player and issue list (not started)
data/       episodes and notes, gitignored
runs/       eval results, gitignored
```

Run every command from the repo root.

## Setup

```
make install
cp .env.example .env
ollama pull qwen3-vl:30b
ollama pull qwen3:32b
make doctor
```

`doctor` checks ffmpeg, the data folder, Ollama, that both models are pulled, and runs a tiny smoke call to each.

## Run eval

```
make eval SYSTEM=random
make eval SYSTEM=naive ARGS=--judge
```

`random` is the timecode-only chance baseline. `naive` sends sampled, time-stamped frames to the detector model with one generic prompt. `--judge` makes the judge model confirm that a timecode match is really the same problem; the random baseline is always computed without the judge, so it is an upper bound for free hits. A unit whose model call fails is shown as FAILED and counted as 0 issues, and the run continues.

## Tests

```
make test
```

## Swapping models

Models are `<provider>:<model>` specs, split on the first colon: `ollama:qwen3-vl:30b`, `openai:gemma-3-27b` (any OpenAI-compatible server, set `OPENAI_BASE_URL`). Set `DETECTOR_MODEL` / `JUDGE_MODEL` in `.env`, or pass `--detector-model` / `--judge-model` through `ARGS`.

## Holdout

The holdout split is locked. It loads only with `--confirm-holdout`; use it sparingly, for final numbers.

## Results

Runs are written to `runs/` (gitignored): one JSON per run with model specs, usage totals, per-unit timings and errors, `log.md`, and `judge_cache.json` so re-scoring is free.
