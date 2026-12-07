import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from evals.dataset import Note
from reviewer.model import ask, model_for
from reviewer.schema import Issue

PROMPT = """A content strategist wrote a review note on a microdrama episode. An automated \
reviewer produced a candidate issue near the same timecode. Do they point at the same problem, \
meaning the same thing would need to be fixed?

Strategist note:
{note}

Candidate issue ({category}):
{issue}

Answer with JSON: {{"same": true or false, "reason": "<one short sentence>"}}"""


class Verdict(BaseModel):
    same: bool
    reason: str


def cache_key(spec: str, note: Note, issue: Issue) -> str:
    raw = json.dumps([spec, note.text, issue.description, issue.category])
    return hashlib.sha256(raw.encode()).hexdigest()


def make_judge(
    spec: str | None = None, cache_path: Path = Path("runs/judge_cache.json")
) -> Callable[[Issue, Note], bool]:
    spec = spec or model_for("judge")
    cache_path = Path(cache_path)
    cache: dict[str, bool] = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def judge(issue: Issue, note: Note) -> bool:
        key = cache_key(spec, note, issue)
        if key not in cache:
            verdict = ask(
                spec,
                PROMPT.format(note=note.text, category=issue.category, issue=issue.description),
                schema=Verdict,
                task="judge",
            )
            cache[key] = verdict.same
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache))
        return cache[key]

    return judge
