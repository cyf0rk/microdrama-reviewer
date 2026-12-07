import difflib
import os
from pathlib import Path

from reviewer.detectors import DETECTORS, Candidate
from reviewer.episode import Episode, prepare
from reviewer.schema import Issue
from reviewer.shotlog import describe_shots
from reviewer.visual import visual

NAMES = [*DETECTORS, "visual"]
SIMILAR_TEXT = 0.8
MAX_PER_SHOT = 2
SHORT_SHOT_S = 3.0
LONG_SHOT_OFFSET_S = 1.0
# roughly how often strategists raise each kind of issue
WEIGHTS = {"visual": 5.0, "clarity": 3.0, "performance": 2.0, "pacing": 1.5, "story": 1.0, "shot_choice": 1.0}


def _duplicate(a: Candidate, b: Candidate) -> bool:
    if a.category == b.category and abs(a.shot - b.shot) <= 1:
        return True
    return difflib.SequenceMatcher(None, a.description.lower(), b.description.lower()).ratio() > SIMILAR_TEXT


def _time(episode: Episode, shot_index: int) -> float | None:
    shot = next((s for s in episode.shots if s.index == shot_index), None)
    if shot is None:
        return None
    return (shot.start + shot.end) / 2 if shot.duration <= SHORT_SHOT_S else shot.start + LONG_SHOT_OFFSET_S


def _interleave(candidates: list[Candidate]) -> list[Candidate]:
    # scores are not comparable across detectors, so each source is ranked on its own
    by_source: dict[str, list[Candidate]] = {}
    for c in sorted(candidates, key=lambda c: -c.score):
        by_source.setdefault(c.source, []).append(c)
    keyed = [
        ((n + 1) / WEIGHTS.get(source, 1.0), -c.score, c)
        for source, items in by_source.items()
        for n, c in enumerate(items)
    ]
    return [c for _, _, c in sorted(keyed, key=lambda k: k[:2])]


def rank(candidates: list[Candidate], episode: Episode) -> list[Issue]:
    per_minute = float(os.environ.get("ISSUES_PER_MINUTE", "6"))
    limit = round(per_minute * episode.duration / 60)
    kept: list[Candidate] = []
    for c in _interleave(candidates):
        if any(_duplicate(k, c) for k in kept):
            continue
        if sum(k.shot == c.shot for k in kept) >= MAX_PER_SHOT:
            continue
        kept.append(c)
        if len(kept) >= limit:
            break
    issues = []
    for c in kept:
        t = _time(episode, c.shot)
        if t is not None:
            issues.append(
                Issue(
                    time=t, category=c.category, description=c.description, severity=c.severity,
                    confidence=c.score, source=c.source,
                )
            )
    return sorted(issues, key=lambda i: i.time)


def review_detectors(
    video_path: Path, names: list[str] | None = None, spec: str | None = None
) -> list[Issue]:
    names = names or list(DETECTORS)
    unknown = [n for n in names if n not in NAMES]
    if unknown:
        raise ValueError(f"unknown detector(s) {unknown}, choose from {sorted(NAMES)}")
    video_path = Path(video_path)
    episode = prepare(video_path)
    log = describe_shots(video_path, episode, spec)
    candidates = [c for name in names if name in DETECTORS for c in DETECTORS[name](episode, log)]
    if "visual" in names:
        candidates += visual(video_path, episode, spec)
    return rank(candidates, episode)


def review(video_path: Path) -> list[Issue]:
    return review_detectors(video_path)
