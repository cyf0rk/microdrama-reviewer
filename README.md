# microdrama-reviewer

Automated reviewer for AI-generated vertical microdrama episodes. It flags issues with timecodes so a content strategist gets a first pass of review notes.

## Layout

```
backend/    Python: review pipeline, eval harness, API
frontend/   Next.js: upload, player and issue list (not started)
data/       episodes and notes, gitignored
runs/       eval results, gitignored
```

Run every command from the repo root.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Run from the repo root:

```
make install
```

## Run eval

```
make eval SYSTEM=random
```

`random` is the timecode-only chance baseline: what guessing timestamps scores for free.

## Tests

```
make test
```

## Holdout

The holdout split is locked. It loads only with `--confirm-holdout`; use it sparingly, for final numbers.

## Results

Runs are written to `runs/` (gitignored): one JSON per run plus a line in `log.md`.
