import io
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from reviewer import director, model
from reviewer.episode import Episode
from reviewer.model import set_fake_responses
from reviewer.shots import Shot
from reviewer.shotlog import contact_sheet
from reviewer.transcript import Line, Word


def make_episode(n=9, black=(), lengths=None) -> Episode:
    shots, t = [], 0.0
    for i in range(n):
        d = (lengths or {}).get(i, 10.0)
        shots.append(Shot(index=i, start=t, end=t + d, motion=1.0, brightness=0.0 if i in black else 90.0, is_black=i in black))
        t += d
    words = [Word(start=1.0, end=2.0, text="hello", probability=0.9)]
    return Episode(duration=t, has_audio=True, shots=shots, lines=[Line(start=1.0, end=2.0, text="hello", words=words)])


@pytest.fixture
def setup(monkeypatch):
    sheets = []

    def fake_sheet(path, shots, height=None):
        sheets.append((path, [s.index for s in shots], height))
        return b"jpeg"

    state = {"episode": make_episode()}
    monkeypatch.setattr(director, "prepare", lambda p: state["episode"])
    monkeypatch.setattr(director, "contact_sheet", fake_sheet)
    state["sheets"] = sheets
    return state


def reply(*notes, consistency=()) -> str:
    changes = [
        {"shot": s, "moment": "start", "category": c, "description": f"hair {s}", "severity": "minor"}
        for s, c in consistency
    ]
    return json.dumps(
        {"consistency": changes, "issues": [{"shot": s, "moment": m, "category": "pacing", "description": f"d{s}", "severity": "minor"} for s, m in notes]}
    )


def test_request_has_sheets_dialogue_prompt_and_schema(setup):
    set_fake_responses(reply())
    director.review_episode(Path("v.mp4"), "fake:m")
    (call,) = model.FAKE_CALLS
    assert setup["sheets"] == [(Path("v.mp4"), [0, 1, 2, 3], 384), (Path("v.mp4"), [4, 5, 6, 7], 384), (Path("v.mp4"), [8], 384)]
    assert call["images"] == [b"jpeg"] * 3
    assert call["system"] == director.SYSTEM
    assert 'SHOT 0 [0:00.0 to 0:10.0, 10.0s] dialogue: "hello"' in call["prompt"]
    assert "SHOT 1 [0:10.0 to 0:20.0, 10.0s] no dialogue" in call["prompt"]
    assert "give at most 20 notes, best first" in call["prompt"]
    assert "hair, outfit" in call["prompt"] and "at most 6 separate notes" in call["prompt"]
    props = call["schema"].model_json_schema()["$defs"]["_Note"]["properties"]
    assert set(props) == {"shot", "moment", "category", "description", "severity"}


def test_black_shots_are_not_sent_and_notes_about_them_are_dropped(setup):
    setup["episode"] = make_episode(black=(2,))
    set_fake_responses(reply((2, "start"), (3, "start")))
    issues = director.review_episode(Path("v.mp4"), "fake:m")
    assert setup["sheets"][0][1] == [0, 1, 3, 4]
    assert "SHOT 2 " not in model.FAKE_CALLS[0]["prompt"]
    assert [i.description for i in issues] == ["d3"]


def test_moment_maps_to_time_and_result_is_sorted_with_source(setup):
    setup["episode"] = make_episode(lengths={1: 20.0})
    # shot 1 spans 10 to 30
    set_fake_responses(reply((1, "end"), (1, "start"), (0, "middle"), (1, "middle"), (7, "start")))
    issues = director.review_episode(Path("v.mp4"), "fake:m")
    assert [round(i.time, 3) for i in issues] == [5.0, 12.0, 20.0, 28.0, 81.0]
    assert {i.source for i in issues} == {"director"}
    assert issues[0].timecode == "0:05.0"


def test_unknown_shots_dropped_and_list_capped(setup):
    notes = [(99, "start")] + [(i % 9, "start") for i in range(30)]
    set_fake_responses(reply(*notes))
    issues = director.review_episode(Path("v.mp4"), "fake:m")
    # the first 20 notes are kept, the unknown one among them is dropped
    assert len(issues) == 19


def test_consistency_notes_have_their_own_cap_and_source(setup):
    issues = [(i % 9, "start") for i in range(20)]
    set_fake_responses(reply(*issues, consistency=[(i, "character_consistency") for i in range(8)]))
    found = director.review_episode(Path("v.mp4"), "fake:m")
    assert [i.description for i in found if i.source == "consistency"] == [f"hair {i}" for i in range(6)]
    assert sum(i.source == "director" for i in found) == 20


def test_consistency_list_only_takes_core_categories(setup):
    bad = reply(consistency=[(0, "pacing")])
    set_fake_responses(bad, bad)
    with pytest.raises(model.ModelError):
        director.review_episode(Path("v.mp4"), "fake:m")


def test_model_comes_from_argument_env_or_default(setup, monkeypatch):
    seen = []

    def fake_ask(spec, prompt, **kw):
        seen.append((spec, kw))
        return director._Reply(issues=[], consistency=[])

    monkeypatch.setattr(director, "ask", fake_ask)
    monkeypatch.delenv("DIRECTOR_MODEL", raising=False)
    director.review_episode(Path("v.mp4"))
    monkeypatch.setenv("DIRECTOR_MODEL", "anthropic:claude-sonnet-5-5")
    director.review_episode(Path("v.mp4"))
    director.review_episode(Path("v.mp4"), "fake:x")
    assert [s for s, _ in seen] == ["anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5-5", "fake:x"]
    assert seen[0][1]["effort"] == "high" and seen[0][1]["max_tokens"] == director.MAX_OUTPUT_TOKENS


def test_no_usable_shots_means_no_call(setup):
    setup["episode"] = make_episode(n=2, black=(0, 1))
    assert director.review_episode(Path("v.mp4"), "fake:m") == []
    assert model.FAKE_CALLS == []


def test_contact_sheet_height_is_a_parameter(tmp_path):
    path = tmp_path / "v.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x284:r=10:d=4", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    shot = Shot(index=0, start=0.0, end=4.0, motion=1.0, brightness=90.0, is_black=False)
    small = Image.open(io.BytesIO(contact_sheet(path, [shot], height=100))).size
    default = Image.open(io.BytesIO(contact_sheet(path, [shot]))).size
    assert small[1] == 100 and default[1] == 320
