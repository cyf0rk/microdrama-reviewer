import io
import json
import logging
import re
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from reviewer import model
from reviewer.episode import Episode
from reviewer.model import ModelError, set_fake_responses
from reviewer.shotlog import PROMPT_VERSION, describe_shots
from reviewer.shots import Shot
from reviewer.transcript import Line, Word

SPEC = "fake:m"


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "v.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x284:r=10:d=12",
            "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )
    return path


def episode(black: tuple[int, ...] = (), n: int = 6) -> Episode:
    shots = [
        Shot(index=i, start=float(i), end=float(i + 1), motion=1.0, brightness=0.0 if i in black else 90.0, is_black=i in black)
        for i in range(n)
    ]
    words = [Word(start=1.2, end=1.8, text="hello there", probability=0.9)]
    return Episode(
        duration=float(n), has_audio=True, shots=shots,
        lines=[Line(start=1.2, end=1.8, text="hello there", words=words)],
    )


def note(i: int) -> dict:
    return {
        "shot": i, "framing": "medium", "subject": f"subject {i}", "people": ["woman, grey hoodie"],
        "face_visible": True, "view": "front", "location": "kitchen", "action": "talks", "expression": "calm",
        "visible_text": "", "focal_point_clear": True, "oddities": "",
    }


def respond(prompt: str) -> str:
    numbers = [int(n) for n in re.findall(r"^SHOT (\d+):", prompt, re.M)]
    return json.dumps({"notes": [note(n) for n in numbers]})


def asked_shots(call: dict) -> list[int]:
    return [int(n) for n in re.findall(r"^SHOT (\d+):", call["prompt"], re.M)]


def test_groups_of_four_with_contact_sheet_and_black_skipped(video, tmp_path):
    set_fake_responses(respond, respond, respond)
    notes = describe_shots(video, episode(black=(2,)), SPEC, tmp_path / "c", group=4)
    assert [n.shot for n in notes] == [0, 1, 3, 4, 5]
    calls = model.FAKE_CALLS
    assert [asked_shots(c) for c in calls] == [[0, 1, 3, 4], [5]]
    first = calls[0]
    assert "dialogue: \"hello there\"" in first["prompt"] and "0:01.0 to 0:02.0" in first["prompt"]
    assert first["schema"].model_json_schema()["properties"]["notes"]["minItems"] == 4
    assert first["schema"].model_json_schema()["properties"]["notes"]["maxItems"] == 4
    (sheet,) = first["images"]
    w, h = Image.open(io.BytesIO(sheet)).size
    assert h == 4 * 320 and w % 3 == 0
    assert calls[1]["schema"].model_json_schema()["properties"]["notes"]["minItems"] == 1


def test_foreign_shot_numbers_dropped_and_missing_shot_retried_alone(video, tmp_path):
    wrong = json.dumps({"notes": [note(0), note(1), note(2), note(99)]})
    set_fake_responses(wrong, respond)
    notes = describe_shots(video, episode(n=4), SPEC, tmp_path / "c")
    assert [n.shot for n in notes] == [0, 1, 2, 3]
    assert [asked_shots(c) for c in model.FAKE_CALLS] == [[0, 1, 2, 3], [3]]


def test_missing_shot_still_missing_is_left_out_with_warning(video, tmp_path, caplog):
    wrong = json.dumps({"notes": [note(0), note(1), note(2), note(99)]})
    set_fake_responses(wrong, json.dumps({"notes": [note(77)]}))
    with caplog.at_level(logging.WARNING, logger="reviewer.shotlog"):
        notes = describe_shots(video, episode(n=4), SPEC, tmp_path / "c")
    assert [n.shot for n in notes] == [0, 1, 2]
    assert "shot 3" in caplog.text


def test_model_error_in_group_retries_shots_one_by_one(video, tmp_path):
    set_fake_responses("not json", "still not json", *[respond] * 4)
    notes = describe_shots(video, episode(n=4), SPEC, tmp_path / "c")
    assert [n.shot for n in notes] == [0, 1, 2, 3]
    assert [asked_shots(c) for c in model.FAKE_CALLS[2:]] == [[0], [1], [2], [3]]


def test_every_shot_failing_raises(video, tmp_path):
    set_fake_responses()
    with pytest.raises(ModelError):
        describe_shots(video, episode(n=2), SPEC, tmp_path / "c")


def test_resume_from_partial_cache(video, tmp_path):
    cache = tmp_path / "c"
    set_fake_responses(respond)
    partial = describe_shots(video, episode(n=6), SPEC, cache)
    assert [n.shot for n in partial] == [0, 1, 2, 3]

    set_fake_responses(respond)
    full = describe_shots(video, episode(n=6), SPEC, cache)
    assert [n.shot for n in full] == [0, 1, 2, 3, 4, 5]
    assert [asked_shots(c) for c in model.FAKE_CALLS] == [[4, 5]]

    set_fake_responses()
    assert describe_shots(video, episode(n=6), SPEC, cache) == full
    assert model.FAKE_CALLS == []


def test_cache_key_depends_on_spec_and_prompt_version(video, tmp_path, monkeypatch):
    cache = tmp_path / "c"
    set_fake_responses(respond)
    describe_shots(video, episode(n=2), SPEC, cache)
    set_fake_responses(respond)
    describe_shots(video, episode(n=2), "fake:other", cache)
    assert len(model.FAKE_CALLS) == 1
    monkeypatch.setattr("reviewer.shotlog.PROMPT_VERSION", PROMPT_VERSION + 1)
    set_fake_responses(respond)
    describe_shots(video, episode(n=2), SPEC, cache)
    assert len(model.FAKE_CALLS) == 1
    assert len(list(cache.glob("*.json"))) == 3
