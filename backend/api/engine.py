import os
from pathlib import Path

from reviewer.director import review_episode
from reviewer.pipeline import review
from reviewer.schema import Issue
from reviewer.watcher import review_video


def run_review(path: Path) -> list[Issue]:
    # the only place the API touches the review engines, chosen per call so it can be switched without a code change
    engine = os.environ.get("REVIEW_ENGINE", "director").strip().lower()
    if engine == "director":
        return review_episode(path)
    if engine == "local":
        return review(path)
    if engine == "watcher":
        return review_video(path)
    raise ValueError(f"unknown REVIEW_ENGINE {engine!r}, choose director, watcher or local")
