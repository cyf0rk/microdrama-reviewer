import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, create_model

from reviewer.detectors import Candidate
from reviewer.episode import Episode
from reviewer.model import ModelError, ask, model_for
from reviewer.schema import Category
from reviewer.shotlog import contact_sheet
from reviewer.shots import Shot

log = logging.getLogger(__name__)

GROUP = 4
CONTEXT = 2
TEMPERATURE = 0.2
PICKS = 2

CATEGORIES: dict[str, Category] = {
    "readable": "clarity",
    "shows_the_line": "clarity",
    "earns_its_place": "pacing",
    "framing": "shot_choice",
    "acting": "performance",
    "looks_real": "visual_defect",
}


class Pick(BaseModel):
    shot: int
    problem: Literal["readable", "shows_the_line", "earns_its_place", "framing", "acting", "looks_real"]
    note: str = Field(max_length=250)
    how_bad: Literal[1, 2, 3, 4, 5]


SYSTEM = (
    "You are a demanding editor of vertical short-form drama. Viewers watch on a phone, once, at full "
    "speed, and swipe away the moment a shot is confusing or dull."
)

PROMPT = """The attached image is a contact sheet. Each row is one shot, labelled "SHOT n" at the left. \
The three columns of a row are the start, the middle and the end of that shot.

{context}Review these shots:
{shots}

In the dialogue, square brackets mark the words heard during that shot when the sentence runs over several shots.

Pick the {count} weakest shots, the worst first. You must pick {count}, even if the shots are good. \
For each one name the problem:
- readable: it is not obvious what is happening, what the object is, or whose hands or body these are
- shows_the_line: the dialogue talks about a thing or place and the picture does not show it
- earns_its_place: the shot adds nothing, just someone standing, breathing or looking, or repeats the shot before
- framing: the subject is too small, too far away, seen from behind or off centre, and hard to read on a phone
- acting: the face or body is blank, or carries the wrong emotion for the moment
- looks_real: a distorted body, a fake-looking effect or an impossible object

For each one also give:
- note: ONE sentence an editor would write about it, naming what is on screen
- how_bad: 1 (a nitpick) to 5 (viewers will swipe away)

These are never a weakness: a sentence continuing in the next shot, not knowing a name or who "he" is, \
a change of expression, a cut to a new scene, dark or coloured lighting.

Return JSON with a "picks" list holding exactly {count} entries, each a different shot."""


def _shot_line(episode: Episode, shot: Shot) -> str:
    said = episode.dialogue(shot)
    return f"SHOT {shot.index}: {shot.duration:.1f}s long, " + (f'dialogue: "{said}"' if said else "no dialogue")


def _pick(video_path: Path, episode: Episode, shots: list[Shot], before: list[Shot], spec: str) -> list[Candidate]:
    context = ""
    if before:
        context = "The shots just before, not in the image:\n" + "\n".join(_shot_line(episode, s) for s in before) + "\n\n"
    # a forced choice, because asked to grade each shot the model calls nearly all of them fine
    n = min(PICKS, len(shots))
    reply = ask(
        spec,
        PROMPT.format(context=context, shots="\n".join(_shot_line(episode, s) for s in shots), count=n),
        system=SYSTEM, images=[contact_sheet(video_path, shots)], temperature=TEMPERATURE, task="visual",
        schema=create_model("PickReply", picks=(list[Pick], Field(min_length=n, max_length=n))),
    )
    wanted = {s.index for s in shots}
    found: dict[int, Candidate] = {}
    for rank, p in enumerate(reply.picks):
        if p.shot in wanted and p.shot not in found and p.note.strip():
            found[p.shot] = Candidate(
                shot=p.shot, category=CATEGORIES[p.problem], severity="critical" if p.how_bad == 5 else "minor",
                description=p.note.strip(), score=p.how_bad / 5 - 0.1 * rank, source="visual",
            )
    return list(found.values())


def visual(video_path: Path, episode: Episode, spec: str | None = None) -> list[Candidate]:
    spec = spec or model_for("detector")
    shots = [s for s in episode.shots if not s.is_black]
    found: list[Candidate] = []
    error: ModelError | None = None
    for i in range(0, len(shots), GROUP):
        try:
            found += _pick(video_path, episode, shots[i : i + GROUP], shots[max(0, i - CONTEXT) : i], spec)
        except ModelError as e:
            log.warning("could not review shots from %d: %s", shots[i].index, e)
            error = e
    if not found and error:
        raise error
    return found
