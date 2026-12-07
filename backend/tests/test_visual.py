import json
import re

import pytest

from reviewer import model, visual as visual_mod
from reviewer.episode import Episode
from reviewer.model import ModelError, set_fake_responses
from reviewer.shots import Shot
from reviewer.transcript import Line, Word
from reviewer.visual import visual


def make_episode(n, lines=()):
    shots = [Shot(index=i, start=i, end=i + 1, motion=1.0, brightness=90.0, is_black=False) for i in range(n)]
    return Episode(duration=n, has_audio=True, shots=shots, lines=list(lines))


def pick(shot, problem="readable", how_bad=3):
    return {"shot": shot, "problem": problem, "how_bad": how_bad, "note": f"not clear {shot}"}


def reply(*picks):
    return json.dumps({"picks": list(picks)})


@pytest.fixture(autouse=True)
def no_frames(monkeypatch):
    monkeypatch.setattr(visual_mod, "contact_sheet", lambda path, shots: b"jpeg")


def test_picks_become_ranked_candidates_with_earlier_shots_as_context():
    set_fake_responses(reply(pick(1), pick(99)), reply(pick(5, "framing", 5), pick(4, "framing", 5)))
    found = visual("v.mp4", make_episode(6), "fake:v")
    assert [(c.shot, c.category, c.severity) for c in found] == [
        (1, "clarity", "minor"), (5, "shot_choice", "critical"), (4, "shot_choice", "critical"),
    ]
    assert found[1].score > found[2].score > found[0].score
    second = model.FAKE_CALLS[1]["prompt"]
    assert re.findall(r"^SHOT (\d+):", second, re.M) == ["2", "3", "4", "5"]


def test_lone_last_shot_gets_one_pick():
    set_fake_responses(reply(pick(0), pick(1)), reply(pick(4)))
    assert [c.shot for c in visual("v.mp4", make_episode(5), "fake:v")] == [0, 1, 4]


def test_failed_group_is_skipped_but_total_failure_raises():
    set_fake_responses("bad", "bad", reply(pick(4)))
    assert [c.shot for c in visual("v.mp4", make_episode(5), "fake:v")] == [4]
    set_fake_responses("bad", "bad")
    with pytest.raises(ModelError):
        visual("v.mp4", make_episode(3), "fake:v")


def test_dialogue_keeps_whole_sentence_and_marks_the_part_in_the_shot():
    words = [Word(start=t, end=t + 0.3, text=w, probability=1) for t, w in [(0.2, "this"), (0.6, "is"), (1.2, "salt.")]]
    ep = make_episode(3, [Line(start=0.2, end=1.5, text="this is salt.", words=words)])
    assert [ep.dialogue(s) for s in ep.shots] == ["[this is] salt.", "this is [salt.]", ""]
    ep.shots[0].end = 2
    assert ep.dialogue(ep.shots[0]) == "this is salt."
