# Microdrama reviewer

Upload a vertical microdrama episode and get the notes a content strategist might write: a timecode, a category, one sentence and a severity, next to the player. Click a note to jump to that moment.

## How it works

1. **Cut.** The episode is split into shots locally with PySceneDetect.
2. **Listen.** Dialogue is transcribed locally with Whisper large-v3, and each word is tied to the shot it is heard in.
3. **Watch.** A smaller copy of the whole episode, with sound, goes to Gemini 3.1 Pro in one request at 2 frames per second, together with the shot list and dialogue. It returns up to 20 notes plus a short list of hair, outfit and prop differences, each naming a shot and the start, middle or end of it.
4. **Or look.** With `REVIEW_ENGINE=director`, every shot becomes a row of three frames (start, middle, end) and Claude reviews the images instead. It found more notes in testing but costs about twice as much (see WRITEUP.md).
5. **Place.** Our code turns that into a timecode using the detected cuts.

## Layout

```
backend/api/        upload API (FastAPI)
backend/reviewer/   shots, transcript, reviewers, model providers, spending cap
backend/evals/      scoring against strategist notes
frontend/           upload page and player (Next.js)
data/ runs/ cache/  episodes, eval results, caches and uploads, all gitignored
```

## Setup

You need [uv](https://docs.astral.sh/uv/), ffmpeg, Node 24 and pnpm. Run every command from the repo root.

```
make install
uvx --from huggingface_hub hf download Systran/faster-whisper-large-v3 --local-dir cache/whisper-large-v3
cp .env.example .env
```

Then add your keys to `.env`:

```
GEMINI_API_KEY=...
ACCESS_CODE=...   # optional, uploads then need this code
```

## Run

In two terminals:

```
make api
make web
```

Open http://127.0.0.1:3000. Videos can be mp4, mov, webm or m4v, up to 500 MB and 10 minutes. Reviews run one at a time.

## Settings

| Variable | Default | What it does |
|---|---|---|
| `GEMINI_API_KEY` | none | Required for reviews with Gemini, the default |
| `ACCESS_CODE` | none | When set, an upload must give this code, so strangers can't spend the budget |
| `REVIEW_ENGINE` | `watcher` | `watcher` is Gemini watching the video with sound, `director` is Claude with contact sheets (more accurate, about twice the cost), `local` is the older Ollama pipeline |
| `WATCHER_MODEL` | `gemini:gemini-3.1-pro-preview` | The Gemini model |
| `WATCHER_FPS` | `2` | Frames per second Gemini sees |
| `MAX_GEMINI_USD` | `5` | Total Gemini spend, after which reviews are refused |
| `ANTHROPIC_API_KEY` | none | Required for `director` |
| `DIRECTOR_MODEL` | `anthropic:claude-opus-5-5` | The Claude model |
| `MAX_SPEND_USD` | `10` | Total Claude spend, after which reviews are refused |
| `WHISPER_MODEL` | `cache/whisper-large-v3` | Folder of the speech model |

Spending is tracked in `cache/spend.json` and `cache/spend_gemini.json`. The worst-case cost is set aside before each request, and kept if the request times out. Deleting the file resets the total, so set a limit with the provider as well.

With Gemini, a smaller copy of each uploaded video, with its sound, is sent to Google in the request and not stored there. With Claude, only frames and dialogue are sent to Anthropic.

## Tests

```
make test
make e2e
```

`test` covers the backend and `e2e` drives the app in a browser. Both use fake reviews, so they cost nothing.

## Measuring accuracy

The eval needs episodes with strategist notes in `data/`, and [Ollama](https://ollama.com) for the local judge:

```
ollama pull qwen3:32b
make eval SYSTEM=director ARGS=--judge
```

A strategist's note counts as found when one of ours is within 3 seconds of it and the judge agrees they describe the same problem. Each note can be matched once. `SYSTEM=director` makes paid requests.

`random`, `naive` and `pipeline` are the other systems. `naive` and `pipeline` use local models and also need `ollama pull qwen3-vl:30b-a3b-instruct`, with `DETECTOR_MODEL=ollama:qwen3-vl:30b-a3b-instruct` in `.env`.

The holdout episodes are for final numbers only, and load only with `SPLIT=holdout ARGS="--judge --confirm-holdout"`.
