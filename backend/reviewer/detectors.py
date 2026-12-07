import os
import statistics
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field, create_model

from reviewer.episode import Episode
from reviewer.model import ask, model_for
from reviewer.schema import Category, format_timecode
from reviewer.shotlog import ShotNote
from reviewer.shots import Shot

LONG_RATIO = 2.0
LONG_FLOOR_S = 3.5
LOW_MOTION_RATIO = 0.75
DIALOGUE_COVER = 0.6
FAST_SHOT_S = 0.8
FAST_RUN = 3
WINDOW = 8
OVERLAP = 2
CRITIC_TEMPERATURE = 0.3


class Candidate(BaseModel):
    shot: int
    category: Category
    severity: Literal["critical", "minor"]
    description: str
    score: float
    source: str


def _clamp(x: float) -> float:
    return min(1.0, max(0.0, x))


def _dialogue_cover(episode: Episode, shot: Shot) -> float:
    covered = sum(
        min(l.end, shot.end) - max(l.start, shot.start) for l in episode.lines_in(shot)
    )
    return covered / shot.duration if shot.duration > 0 else 0.0


def _runs[T](items: list[T], keep: Callable[[T], bool], index: Callable[[T], int]) -> list[list[T]]:
    runs: list[list[T]] = []
    previous: T | None = None
    for item in items:
        if keep(item) and previous is not None and keep(previous) and index(previous) == index(item) - 1:
            runs[-1].append(item)
        elif keep(item):
            runs.append([item])
        previous = item
    return [r for r in runs if len(r) >= 2]


def pacing(episode: Episode, log: list[ShotNote]) -> list[Candidate]:
    shots = [s for s in episode.shots if not s.is_black]
    if not shots:
        return []
    median = statistics.median(s.duration for s in shots)
    median_motion = statistics.median(s.motion for s in shots)
    found: list[Candidate] = []
    for s in shots:
        if s.duration < max(LONG_FLOOR_S, LONG_RATIO * median) or s.motion > LOW_MOTION_RATIO * median_motion:
            continue
        ratio = s.duration / median
        score = _clamp(0.3 + 0.15 * (ratio - LONG_RATIO))
        if _dialogue_cover(episode, s) > DIALOGUE_COVER:
            score *= 0.5
        found.append(
            Candidate(
                shot=s.index, category="pacing", severity="minor", score=min(score, 0.8), source="pacing",
                description=f"Shot holds for {s.duration:.1f}s ({ratio:.1f}x the episode median) with almost no movement, so the scene drags",
            )
        )
    for run in _runs(shots, lambda s: s.duration < FAST_SHOT_S, lambda s: s.index):
        if len(run) >= FAST_RUN:
            found.append(
                Candidate(
                    shot=run[0].index, category="pacing", severity="minor", source="pacing",
                    score=min(0.8, 0.4 + 0.1 * (len(run) - FAST_RUN)),
                    description=f"{len(run)} shots in a row under {FAST_SHOT_S}s each from {format_timecode(run[0].start)}, too fast to read",
                )
            )
    return found


def shot_choice(episode: Episode, log: list[ShotNote]) -> list[Candidate]:
    found: list[Candidate] = []
    for label, keep in (
        ("wide shots", lambda n: n.framing == "wide"),
        ("shots from behind", lambda n: n.view == "back"),
    ):
        for run in _runs(log, keep, lambda n: n.shot):
            found.append(
                Candidate(
                    shot=run[1].shot, category="shot_choice", severity="minor", source="shot_choice",
                    score=min(0.6, 0.3 + 0.1 * (len(run) - 2)),
                    description=f"{len(run)} {label} in a row (shots {run[0].shot} to {run[-1].shot}) with no change of angle, so the viewer gets no new information",
                )
            )
    for note in log:
        if not note.focal_point_clear:
            found.append(
                Candidate(
                    shot=note.shot, category="shot_choice", severity="minor", source="shot_choice", score=0.5,
                    description=f"No clear focal point in this shot of {note.subject or 'the scene'}, so it is unclear where to look",
                )
            )
    return found


SYSTEM = (
    "You are an experienced film editor giving notes on a vertical microdrama episode. "
    "You work from a written shot log made by someone else, not from the pictures. "
    "You cannot hear the audio, so never say anything about voices, sound or music."
)

NOT_AN_ISSUE = """These are NOT issues, never report them:
- an intentional cut to a new scene or a time jump
- fades, and black frames
- supernatural or fantasy effects that belong to the story
- stylised or dramatic lighting
- burned-in captions showing only part of a sentence, they follow the speech word by word
- a sentence that continues in another shot; square brackets mark the words heard during that shot
- anything you are not sure about, leave it out"""

OUTPUT = """For each issue give:
- shot: the number of one shot from the list above, never a shot that is not listed
- description: ONE sentence naming the specific problem and referring to what is on screen
- confidence: 0 to 1, how sure you are that a viewer would notice it

Return JSON with an "issues" list of at most {limit} issues, the most important first. \
Return an empty list if you find no real problem."""

CLARITY_PROMPT = """Below is part of the shot log of an episode, with the dialogue of each shot.

{log}

Imagine a first-time viewer who knows nothing about the story and watches once at full speed. \
Find the places where it is unclear:
- who a person is
- where we are
- what is happening
- which object or person the dialogue refers to
- whose point of view we are seeing
- or where the picture does not show what the line is talking about

{not_issue}

{output}"""

PERFORMANCE_PROMPT = """Below are shots of an episode that have dialogue or a visible expression, \
with the dialogue of each shot.

{log}

Judge the acting as it can be seen. Find the places where:
- the visible expression or action does not fit the line or the moment
- a reaction shot is missing where one is needed
- the expression is flat or plainly wrong for the emotion of the scene

Only talk about faces, body and action. You cannot hear the audio, so say nothing about the voice.

{not_issue}

{output}"""

STORY_PROMPT = """Below is the full shot log of one episode, with the dialogue of each shot.

{log}

Judge it as a story told in a short vertical episode that has to hook the viewer at once. Find:
- a weak opening, meaning nothing engaging in the first 3 seconds
- logic gaps, where something happens without a cause or a character knows what they could not
- shots that add nothing, repeating what was already shown
- actions with no motivation
- a weak ending, with no hook or question that makes the viewer continue

{not_issue}

{output}"""


class CriticItem(BaseModel):
    shot: int
    description: str
    confidence: float


def _critic_spec(spec: str | None) -> str:
    return spec or (model_for("critic") if os.environ.get("CRITIC_MODEL") else model_for("judge"))


def _format_log(episode: Episode, notes: list[ShotNote]) -> str:
    shots = {s.index: s for s in episode.shots}
    blocks = []
    for n in notes:
        s = shots[n.shot]
        parts = [
            n.framing.replace("_", " "), n.subject, f"people: {'; '.join(n.people) or 'none'}",
            f"location: {n.location}", f"action: {n.action}",
        ]
        if n.expression:
            parts.append(f"expression: {n.expression}")
        if n.visible_text:
            parts.append(f"text in scene: {n.visible_text}")
        if n.oddities:
            parts.append(f"oddity: {n.oddities}")
        speech = episode.dialogue(s)
        said = f'"{speech}"' if speech else "none"
        blocks.append(
            f"SHOT {n.shot} [{format_timecode(s.start)} to {format_timecode(s.end)}] "
            f"{'. '.join(parts)}. Dialogue: {said}"
        )
    return "\n".join(blocks)


def _critic(
    episode: Episode, notes: list[ShotNote], prompt: str, category: Category, limit: int, spec: str,
) -> list[Candidate]:
    reply_model = create_model("CriticReply", issues=(list[CriticItem], Field(max_length=limit)))
    text = prompt.format(
        log=_format_log(episode, notes), not_issue=NOT_AN_ISSUE, output=OUTPUT.format(limit=limit)
    )
    reply = ask(
        spec, text, system=SYSTEM, schema=reply_model, temperature=CRITIC_TEMPERATURE, task=category,
    )
    shown = {n.shot for n in notes}
    return [
        Candidate(
            shot=i.shot, category=category, severity="minor", description=i.description.strip(),
            score=_clamp(i.confidence), source=category,
        )
        for i in reply.issues
        if i.shot in shown and i.description.strip()
    ]


def _windows(notes: list[ShotNote]) -> list[list[ShotNote]]:
    if not notes:
        return []
    step = WINDOW - OVERLAP
    return [notes[i : i + WINDOW] for i in range(0, max(len(notes) - OVERLAP, 1), step)]


def clarity(episode: Episode, log: list[ShotNote], spec: str | None = None) -> list[Candidate]:
    spec = _critic_spec(spec)
    return [
        c for w in _windows(log) for c in _critic(episode, w, CLARITY_PROMPT, "clarity", 4, spec)
    ]


def performance(episode: Episode, log: list[ShotNote], spec: str | None = None) -> list[Candidate]:
    spec = _critic_spec(spec)
    shots = {s.index: s for s in episode.shots}
    relevant = [n for n in log if n.expression or episode.dialogue(shots[n.shot])]
    return [
        c for w in _windows(relevant)
        for c in _critic(episode, w, PERFORMANCE_PROMPT, "performance", 3, spec)
    ]


def story(episode: Episode, log: list[ShotNote], spec: str | None = None) -> list[Candidate]:
    if not log:
        return []
    return _critic(episode, log, STORY_PROMPT, "story", 10, _critic_spec(spec))


DETECTORS: dict[str, Callable[..., list[Candidate]]] = {
    "pacing": pacing,
    "shot_choice": shot_choice,
    "clarity": clarity,
    "performance": performance,
    "story": story,
}
