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

## Tests

```
make test
```
