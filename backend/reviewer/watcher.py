import os
import subprocess
import tempfile
import time
from pathlib import Path

from reviewer import director, gemini
from reviewer.episode import prepare
from reviewer.model import USAGE, ModelError, PaidModelError, parse_spec
from reviewer.schema import Issue

DEFAULT_MODEL = "gemini:gemini-3.1-pro-preview"
DEFAULT_FPS = 2.0
PROXY_HEIGHT = 720
MAX_OUTPUT_TOKENS = 32000
TIMEOUT_S = 900
WORK_DIR = Path(__file__).resolve().parents[2] / "cache" / "proxies"

INTRO = """You are watching one whole episode as a video, and you hear its sound too. The detected shots follow, in order, \
with their start and end times.

{shots}

"""
AUDIO = """

As well as the picture, review what you hear: voice delivery and intonation (flat, wrong for the emotion, robotic, \
mispronounced), music and sound (mismatched, abrupt, too loud, missing or fake effects) and lip-sync (mouths that do not \
match the speech). Use the categories "audio", "performance" or "dialogue" for these. In "issues", mix them with the picture notes by how likely a \
strategist would write each."""

# built from director's parts, so the wording shared with it cannot drift
PROMPT = (
    INTRO + director.TRANSCRIPT_NOTE + director.EARLIER_EPISODES_NOTE + AUDIO + director.STRATEGIST
    + director.CONSISTENCY.replace("in the images", "in the video")
)
PROMPT += (
    "\n\nGive the full {limit} general notes. Watch frame by frame for short glitches, faces, hands and objects "
    "that change, and moments where the story or emotion does not land; there are almost always more problems "
    "than you first see."
)


def fps() -> float:
    raw = os.environ.get("WATCHER_FPS", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_FPS
    except ValueError:
        value = 0.0
    if not 0 < value <= 24:
        raise ModelError("WATCHER_FPS must be above 0 and at most 24")
    return value


def make_proxy(video_path: Path, out: Path) -> None:
    # passthrough keeps every frame time, so a note's time matches the original
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path), "-vf", f"scale=-2:min({PROXY_HEIGHT}\\,ih)",
        "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", "-y", str(out),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
    except (subprocess.CalledProcessError, OSError) as e:
        raise ModelError(f"could not make the video proxy with ffmpeg: {type(e).__name__}") from e


def review_video(video_path: Path, spec: str | None = None) -> list[Issue]:
    spec = spec or os.environ.get("WATCHER_MODEL") or DEFAULT_MODEL
    provider, name = parse_spec(spec)
    if provider != "gemini":
        raise ModelError(f"the watcher only supports gemini models, got {provider!r}")
    rate = fps()
    # refuse before any work when the key or the price is missing
    gemini.api_key()
    gemini.prices(name)

    video_path = Path(video_path)
    episode = prepare(video_path)
    shots = [s for s in episode.shots if not s.is_black]
    if not shots:
        return []

    prompt = PROMPT.format(
        shots=director.shot_listing(episode, shots), limit=director.LIMIT, consistency_limit=director.CONSISTENCY_LIMIT
    )
    # client footage must not leave the project folder, even for a moment
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK_DIR) as tmp:
        proxy = Path(tmp) / "proxy.mp4"
        make_proxy(video_path, proxy)
        video = proxy.read_bytes()
    started = time.monotonic()
    try:
        text, tokens_in, tokens_out, cost = gemini.generate(
            name, prompt, director.SYSTEM, video, episode.duration, rate, director._Reply,
            TIMEOUT_S, MAX_OUTPUT_TOKENS,
        )
    except PaidModelError as e:
        USAGE.add(spec, "watcher", e.tokens_in, e.tokens_out, time.monotonic() - started, e.cost_usd)
        raise
    USAGE.add(spec, "watcher", tokens_in, tokens_out, time.monotonic() - started, cost)
    try:
        reply = director._Reply.model_validate_json(text)
    except ValueError as e:
        # no retry, a second paid call needs its own decision
        raise ModelError(f"{spec} returned invalid JSON: {e}") from e
    return director.notes_to_issues(reply, shots, "watcher")
