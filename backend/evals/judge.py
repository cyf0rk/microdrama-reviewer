import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from evals.dataset import Note
from reviewer.model import ask, model_for
from reviewer.schema import Issue

PROMPT = """A content strategist wrote a review note on a microdrama episode. An automated \
reviewer wrote an issue near the same timecode. Decide whether they raise the same problem.

They are the same only if an editor who fixed the issue would also have dealt with the note. \
Being about the same moment, person or object is not enough, and neither is both being vaguely negative. \
If the note is short or vague ("not clear", "what is this?"), the issue must be about that same kind of \
problem. If the note only asks for a creative change, the issue must name the weakness that change fixes.

Strategist note:
{note}

Issue from the automated reviewer ({category}):
{issue}

Answer with JSON: {{"reason": "<one short sentence: what each one wants fixed>", "same": true or false}}"""


class Verdict(BaseModel):
    reason: str
    same: bool


def cache_key(spec: str, note: Note, issue: Issue) -> str:
    raw = json.dumps([PROMPT, spec, note.text, issue.description, issue.category])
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
