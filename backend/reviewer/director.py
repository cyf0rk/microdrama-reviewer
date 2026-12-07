import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from reviewer.episode import Episode, prepare
from reviewer.model import ask
from reviewer.schema import Category, Issue, format_timecode
from reviewer.shotlog import contact_sheet

DEFAULT_MODEL = "anthropic:claude-opus-5-5"
LIMIT = 20
# kept apart from the other notes, so neither kind crowds out the other
CONSISTENCY_LIMIT = 6
SHEET_HEIGHT = 384
SHOTS_PER_SHEET = 4
EFFORT = "high"
# bounds the worst case that is reserved against the spending cap, thinking counts toward it
MAX_OUTPUT_TOKENS = 32000
TIMEOUT_S = 900
# where in the shot each moment falls
MOMENTS = {"start": 0.1, "middle": 0.5, "end": 0.9}

SYSTEM = (
    "You are an experienced content strategist reviewing AI-generated vertical microdramas before release. "
    "Viewers watch on a phone, once, at full speed, and swipe away when a shot is confusing, dull or fake."
)

# the prompt is built from parts so the watcher can share the wording that applies to it
SHEETS_INTRO = """The images are contact sheets of one whole episode, in order. Each row is one shot, labelled "SHOT n"; \
its three columns are the start, middle and end of the shot.

"""
TRANSCRIPT_NOTE = """Square brackets mark the words heard during a shot when the sentence runs over several shots. The transcript is \
automatic and may contain errors."""
NO_AUDIO_NOTE = " You cannot hear the audio."
EARLIER_EPISODES_NOTE = " Viewers may have seen earlier episodes."
STRATEGIST = """

Write the notes a strategist would give the editor. On this first pass you are not a continuity checker: strategists watch like a \
viewer and ask, shot by shot, "would I keep watching, and do I get it?" In order of how often they complain:
1. Clarity: at first glance you can't tell what is shown, who or whose hands or whose camera it is, or where we are; \
or a line mentions a thing, place or event and the picture does not show it.
2. Pace and purpose: the shot or scene is slow, too long or repeats itself, adds nothing (someone just standing, \
breathing, looking, walking), or cuts away before it lands.
3. Character and emotion: the attitude is wrong for who this person is and what they want now (too soft, too calm, not \
threatening, not annoyed enough), a reaction is missing, or a big moment has no visible cost.
4. Shot choice: too wide, from behind, nothing in the centre, several similar shots in a row, cuts that do not flow.
5. Story and dialogue: why would they do, know or say that; a line that is flat or should be cut; a weak opening or ending.
6. Effects or characters that look fake enough to pull a viewer out.

Go through the episode from start to end before choosing. In "issues", give at most {limit} notes, best first, ordered by how likely \
a strategist would write that same note. Each is ONE plain, concrete sentence naming one problem in one shot. For \
"moment", say whether the problem shows at the start, middle or end of that shot, and for a scene-long problem use the \
shot where a viewer first feels it."""
CONSISTENCY = """

Then go through it a second time as a script supervisor. Follow each character and each place from shot to shot, and \
in "consistency" give at most {consistency_limit} separate notes, clearest first, on:
- a character's face, hair, outfit, age, skin or wounds changing between shots or within one
- props, location, lighting or time of day that jump between shots
- distorted hands, faces or bodies, rendering glitches, or on-screen text a viewer is meant to read but can't
Only report a difference you can see in the images and the story does not explain, such as a new day, a change of \
clothes or a transformation. Name what it was and what it became, and give the shot where it changes. Leave the list \
short or empty if the episode holds together, and don't repeat a note from "issues"."""
PROMPT = (
    SHEETS_INTRO + "{shots}\n\n" + TRANSCRIPT_NOTE + NO_AUDIO_NOTE + EARLIER_EPISODES_NOTE + STRATEGIST + CONSISTENCY
)


class _Note(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shot: int
    moment: Literal["start", "middle", "end"]
    category: Category
    description: str
    severity: Literal["critical", "minor"]


class _ConsistencyNote(_Note):
    category: Literal["character_consistency", "continuity", "visual_defect"]


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    issues: list[_Note]
    consistency: list[_ConsistencyNote]


def shot_listing(episode: Episode, shots: list) -> str:
    lines = []
    for s in shots:
        said = episode.dialogue(s)
        lines.append(
            f"SHOT {s.index} [{format_timecode(s.start)} to {format_timecode(s.end)}, {s.duration:.1f}s] "
            + (f'dialogue: "{said}"' if said else "no dialogue")
        )
    return "\n".join(lines)


def notes_to_issues(reply: _Reply, shots: list, source: str) -> list[Issue]:
    by_index = {s.index: s for s in shots}
    issues = []
    # the schema cannot cap the lists, so the caps are applied here, keeping the best first
    found = [(source, n) for n in reply.issues[:LIMIT]]
    found += [("consistency", n) for n in reply.consistency[:CONSISTENCY_LIMIT]]
    for src, note in found:
        shot = by_index.get(note.shot)
        if shot is None:
            continue
        issues.append(
            Issue(
                time=shot.start + shot.duration * MOMENTS[note.moment], category=note.category,
                description=note.description, severity=note.severity, source=src,
            )
        )
    return sorted(issues, key=lambda i: i.time)


def review_episode(video_path: Path, spec: str | None = None) -> list[Issue]:
    spec = spec or os.environ.get("DIRECTOR_MODEL") or DEFAULT_MODEL
    video_path = Path(video_path)
    episode = prepare(video_path)
    shots = [s for s in episode.shots if not s.is_black]
    if not shots:
        return []

    images = [
        contact_sheet(video_path, shots[i : i + SHOTS_PER_SHEET], height=SHEET_HEIGHT)
        for i in range(0, len(shots), SHOTS_PER_SHEET)
    ]
    reply = ask(
        spec, PROMPT.format(shots=shot_listing(episode, shots), limit=LIMIT, consistency_limit=CONSISTENCY_LIMIT),
        system=SYSTEM, images=images, schema=_Reply,
        timeout=TIMEOUT_S, task="director", effort=EFFORT, max_tokens=MAX_OUTPUT_TOKENS,
    )
    return notes_to_issues(reply, shots, "director")
