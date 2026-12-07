import hashlib
import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, create_model

from reviewer.episode import Episode, file_sha256, shot_frames
from reviewer.frames import label_frame, tile_frames
from reviewer.model import ModelError, ask, model_for
from reviewer.schema import format_timecode
from reviewer.shots import Shot

log = logging.getLogger(__name__)

# bump when the prompt or the ShotNote fields change, so stale caches are ignored
PROMPT_VERSION = 1
SHEET_HEIGHT = 320
TEMPERATURE = 0.2


class ShotNote(BaseModel):
    shot: int
    framing: Literal["wide", "medium", "close_up", "extreme_close_up", "insert", "unclear"]
    subject: str
    people: list[str]
    face_visible: bool
    view: Literal["front", "side", "back", "none"]
    location: str
    action: str
    expression: str
    visible_text: str
    focal_point_clear: bool
    oddities: str


SYSTEM = (
    "You are a script supervisor logging the shots of an AI-generated vertical microdrama episode. "
    "You describe only what is visible, factually and briefly. You never judge quality or give opinions."
)

PROMPT = """The attached image is a contact sheet. Each row is one shot, labelled "SHOT n" at the left. \
The three columns of a row are the start, the middle and the end of that shot.

Log these shots:
{shots}

For each shot give:
- shot: the number from the label
- framing: wide, medium, close_up, extreme_close_up, insert (a cutaway to an object or detail) or unclear
- subject: the main thing in frame
- people: one short visual description per person visible, for example "woman, long dark hair, grey hoodie" (an empty list if nobody)
- face_visible: true if a face can be seen
- view: how the main person is turned to the camera: front, side, back, or none if no person
- location: where the shot takes place
- action: what happens in the shot, from the first column to the last
- expression: the visible facial expression, or "" if no face is visible
- visible_text: text that is part of the scene (signs, screens, papers), not the burned-in captions that repeat the dialogue; "" if none
- focal_point_clear: true if it is obvious where the viewer should look
- oddities: anything physically wrong, distorted or unreadable (extra fingers, melted faces, garbled letters), or "" if none

Describe only. Do not judge, do not suggest fixes. Do not mention timing. \
Return JSON with a "notes" list holding exactly {count} entries, one per shot, in order."""


def _reply_model(count: int) -> type[BaseModel]:
    return create_model(
        "ShotLogReply", notes=(list[ShotNote], Field(min_length=count, max_length=count))
    )


def contact_sheet(video_path: Path, shots: list[Shot], height: int | None = None) -> bytes:
    cells: list[bytes] = []
    for shot in shots:
        jpegs = [j for _, j in shot_frames(video_path, shot, n=3, height=height or SHEET_HEIGHT)]
        if not jpegs:
            raise ModelError(f"no frames could be read for shot {shot.index}")
        while len(jpegs) < 3:
            jpegs.append(jpegs[-1])
        jpegs[0] = label_frame(jpegs[0], f"SHOT {shot.index}")
        cells.extend(jpegs)
    return tile_frames(cells, cols=3, rows=len(shots))[0]


def _shot_line(episode: Episode, shot: Shot) -> str:
    speech = episode.dialogue(shot)
    said = f' dialogue: "{speech}"' if speech else " no dialogue"
    return f"SHOT {shot.index}: {format_timecode(shot.start)} to {format_timecode(shot.end)},{said}"


def _describe_group(
    video_path: Path, episode: Episode, shots: list[Shot], spec: str
) -> dict[int, ShotNote]:
    prompt = PROMPT.format(
        shots="\n".join(_shot_line(episode, s) for s in shots), count=len(shots)
    )
    reply = ask(
        spec, prompt, system=SYSTEM, images=[contact_sheet(video_path, shots)],
        schema=_reply_model(len(shots)), temperature=TEMPERATURE, task="shotlog",
    )
    wanted = {s.index for s in shots}
    found: dict[int, ShotNote] = {}
    for note in reply.notes:
        if note.shot in wanted:
            found.setdefault(note.shot, note)
    return found


def _cache_path(cache_dir: Path, video_path: Path, spec: str) -> Path:
    key = hashlib.sha256(f"{file_sha256(video_path)}|{spec}|{PROMPT_VERSION}".encode()).hexdigest()
    return Path(cache_dir) / f"{key}.json"


def _load(path: Path) -> dict[int, ShotNote]:
    if not path.exists():
        return {}
    try:
        notes = [ShotNote.model_validate(n) for n in json.loads(path.read_text())["notes"]]
    except (ValidationError, ValueError, KeyError, TypeError, OSError):
        return {}
    return {n.shot: n for n in notes}


def _save(path: Path, notes: dict[int, ShotNote]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"notes": [notes[k].model_dump() for k in sorted(notes)]}))
    tmp.replace(path)


def describe_shots(
    video_path: Path,
    episode: Episode,
    spec: str | None = None,
    cache_dir: Path = Path("cache/shotlog"),
    group: int = 4,
) -> list[ShotNote]:
    video_path = Path(video_path)
    spec = spec or model_for("detector")
    path = _cache_path(cache_dir, video_path, spec)
    notes = _load(path)
    shots = [s for s in episode.shots if not s.is_black]
    last_error: ModelError | None = None
    for start in range(0, len(shots), group):
        chunk = [s for s in shots[start : start + group] if s.index not in notes]
        if not chunk:
            continue
        try:
            found = _describe_group(video_path, episode, chunk, spec)
        except ModelError as e:
            last_error = e
            found = {}
        notes.update(found)
        if len(chunk) > 1:
            for shot in [s for s in chunk if s.index not in found]:
                try:
                    notes.update(_describe_group(video_path, episode, [shot], spec))
                except ModelError as e:
                    last_error = e
        for shot in chunk:
            if shot.index not in notes:
                log.warning("no description for shot %d, leaving it out", shot.index)
        _save(path, notes)
    if shots and not any(s.index in notes for s in shots):
        raise ModelError(f"no shot could be described: {last_error}")
    return [notes[s.index] for s in shots if s.index in notes]
