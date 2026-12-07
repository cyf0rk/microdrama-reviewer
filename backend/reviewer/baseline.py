import os
from pathlib import Path

from pydantic import BaseModel, Field

from reviewer.frames import duration_s, labeled_frames, tile_frames
from reviewer.model import ask, model_for
from reviewer.schema import Category, Issue

MAX_ISSUES = 25

SYSTEM = (
    "You are a content strategist reviewing an AI-generated vertical microdrama episode. "
    "You are shown frames sampled in order from the episode, each stamped with its time in the "
    "top-left corner as minutes:seconds."
)

PROMPT = """The attached images are contact sheets of frames from one episode, one frame every {step:.1f} seconds or so. Each sheet holds up to four frames, read left to right then top to bottom, and the sheets are in order.

List the issues a strategist would flag: character consistency, continuity, visual defects, \
on-screen text, story, pacing and clarity problems.

For each issue give:
- time: seconds from the start of the episode, taken from the frame labels (the label 1:05.0 means 65.0 seconds)
- category: one of {categories}
- description: one sentence
- severity: "critical" or "minor"

Return JSON with an "issues" list of at most {max_issues} issues, the most important ones, without repeating any. Return an empty list only if you see no problems."""


class RawIssue(BaseModel):
    time: float
    category: Category
    description: str
    severity: str


class NaiveReview(BaseModel):
    # enforced while decoding, otherwise the model lists issues until it runs out of tokens
    issues: list[RawIssue] = Field(max_length=MAX_ISSUES)


def review_naive(video_path: Path, spec: str | None = None) -> list[Issue]:
    spec = spec or model_for("detector")
    every_s = float(os.environ.get("NAIVE_EVERY_S", "2.0"))
    max_frames = int(os.environ.get("NAIVE_MAX_FRAMES", "48"))
    duration = duration_s(Path(video_path))
    frames = labeled_frames(video_path, every_s=every_s, max_frames=max_frames)
    step = max(every_s, duration / max_frames)
    prompt = PROMPT.format(step=step, categories=", ".join(Category.__args__), max_issues=MAX_ISSUES)
    review = ask(
        spec, prompt, system=SYSTEM, images=tile_frames([j for _, j in frames]), schema=NaiveReview, task="naive",
        # at 0 the model falls into repeating one complaint at 0:00
        temperature=float(os.environ.get("NAIVE_TEMPERATURE", "0.7")),
    )
    return [
        Issue(
            time=min(max(r.time, 0.0), duration),
            category=r.category,
            description=r.description,
            severity="critical" if r.severity == "critical" else "minor",
            source="naive",
        )
        for r in review.issues
    ]
