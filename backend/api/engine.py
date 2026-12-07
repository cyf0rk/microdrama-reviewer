from pathlib import Path

from reviewer.pipeline import review
from reviewer.schema import Issue


def run_review(path: Path) -> list[Issue]:
    # the only place the API touches the review pipeline, so the engine can be swapped here
    return review(path)
