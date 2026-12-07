import json
import re

import pytest

from reviewer import model
from reviewer.detectors import clarity, pacing, performance, shot_choice, story
from reviewer.episode import Episode
from reviewer.model import ModelError, set_fake_responses
from reviewer.shotlog import ShotNote
from reviewer.shots import Shot
from reviewer.transcript import Line, Word


def make_episode(durations, motion=1.0, lines=()) -> Episode:
    shots, t = [], 0.0
    for i, d in enumerate(durations):
        m = motion[i] if isinstance(motion, list) else motion
        shots.append(Shot(index=i, start=t, end=t + d, motion=m, brightness=90.0, is_black=False))
        t += d
    return Episode(duration=t, has_audio=True, shots=shots, lines=list(lines))


def line(start, end, text="hello there"):
    return Line(start=start, end=end, text=text, words=[Word(start=start, end=end, text=text, probability=0.9)])


def note(i, **kw) -> ShotNote:
    base = dict(
        shot=i, framing="medium", subject="a woman", people=["woman, grey hoodie"], face_visible=True,
        view="front", location="kitchen", action="talks", expression="", visible_text="",
        focal_point_clear=True, oddities="",
    )
    return ShotNote(**(base | kw))


def full_log(n, **kw):
    return [note(i, **kw) for i in range(n)]


def test_pacing_flags_long_static_shot():
    ep = make_episode([2, 2, 2, 7, 2], motion=[3, 3, 3, 0.2, 3])
    (c,) = [c for c in pacing(ep, []) if c.shot == 3]
    assert c.category == "pacing" and c.source == "pacing" and 0 < c.score <= 1
    longer = make_episode([2, 2, 2, 12, 2], motion=[3, 3, 3, 0.2, 3])
    (c2,) = pacing(longer, [])
    assert c2.score > c.score


def test_pacing_ignores_moving_short_or_dialogue_heavy_shots():
    assert pacing(make_episode([2, 2, 2, 7, 2], motion=3.0), []) == []
    assert pacing(make_episode([3, 3, 3, 3.4, 3], motion=0.0), []) == []
    quiet = pacing(make_episode([2, 2, 2, 7, 2], motion=[3, 3, 3, 0.2, 3]), [])
    talky = pacing(make_episode([2, 2, 2, 7, 2], motion=[3, 3, 3, 0.2, 3], lines=[line(6.0, 12.0)]), [])
    assert talky[0].score < quiet[0].score


def test_pacing_fast_run():
    ep = make_episode([2, 0.5, 0.5, 0.5, 2, 2])
    (c,) = pacing(ep, [])
    assert c.shot == 1 and "too fast" in c.description
    assert pacing(make_episode([2, 0.5, 0.5, 2, 0.5, 2]), []) == []


def test_shot_choice_wide_back_and_focal():
    ep = make_episode([2] * 6)
    log = [
        note(0, framing="wide"), note(1, framing="wide"), note(2),
        note(3, view="back"), note(4, view="back"), note(5, focal_point_clear=False),
    ]
    found = shot_choice(ep, log)
    assert {c.shot for c in found} == {1, 4, 5}
    assert all(c.category == "shot_choice" and c.source == "shot_choice" for c in found)


def test_shot_choice_negative():
    ep = make_episode([2] * 5)
    log = [note(0, framing="wide"), note(1), note(2, framing="wide"), note(3, view="back"), note(4)]
    assert shot_choice(ep, log) == []
    gap = [note(0, framing="wide"), note(2, framing="wide")]
    assert shot_choice(ep, gap) == []


def reply(*items):
    return json.dumps({"issues": [{"shot": s, "description": d, "confidence": c} for s, d, c in items]})


def shown(prompt):
    return [int(n) for n in re.findall(r"^SHOT (\d+) \[", prompt, re.M)]


def test_clarity_windows_overlap_and_drop_foreign_shots():
    ep = make_episode([2] * 14)
    set_fake_responses(reply((1, "who is she", 0.8), (99, "nope", 0.9)), reply((12, "where are we", 0.6)))
    found = clarity(ep, full_log(14), "fake:c")
    assert [shown(c["prompt"]) for c in model.FAKE_CALLS] == [list(range(0, 8)), list(range(6, 14))]
    assert [(c.shot, c.score, c.category, c.source) for c in found] == [
        (1, 0.8, "clarity", "clarity"), (12, 0.6, "clarity", "clarity"),
    ]
    call = model.FAKE_CALLS[0]
    assert call["schema"].model_json_schema()["properties"]["issues"]["maxItems"] == 4
    assert "first-time viewer" in call["prompt"] and "NOT issues" in call["prompt"]


def test_critic_drops_shot_not_in_window_even_if_in_episode():
    ep = make_episode([2] * 14)
    set_fake_responses(reply((10, "far away", 0.9)), reply((2, "earlier", 0.9)))
    assert clarity(ep, full_log(14), "fake:c") == []


def test_clarity_clamps_confidence():
    set_fake_responses(reply((0, "x", 1.7)))
    (c,) = clarity(make_episode([2, 2]), full_log(2), "fake:c")
    assert c.score == 1.0


def test_critic_failure_raises_model_error():
    set_fake_responses("garbage", "garbage")
    with pytest.raises(ModelError):
        clarity(make_episode([2, 2]), full_log(2), "fake:c")


def test_critic_model_env_overrides_judge(monkeypatch):
    monkeypatch.setenv("JUDGE_MODEL", "fake:judge")
    set_fake_responses(reply(), reply())
    clarity(make_episode([2, 2]), full_log(2))
    assert model.FAKE_CALLS[0]["model"] == "judge"
    monkeypatch.setenv("CRITIC_MODEL", "fake:critic")
    clarity(make_episode([2, 2]), full_log(2))
    assert model.FAKE_CALLS[1]["model"] == "critic"


def test_performance_only_shots_with_dialogue_or_expression():
    ep = make_episode([2] * 5, lines=[line(2.2, 3.5)])
    log = [note(0), note(1), note(2), note(3, expression="smiling"), note(4)]
    set_fake_responses(reply((3, "smile during bad news", 0.7)))
    found = performance(ep, log, "fake:c")
    call = model.FAKE_CALLS[0]
    assert shown(call["prompt"]) == [1, 3]
    assert call["schema"].model_json_schema()["properties"]["issues"]["maxItems"] == 3
    assert "cannot hear" in call["system"].lower() or "can't hear" in call["prompt"].lower()
    assert [(c.shot, c.category) for c in found] == [(3, "performance")]


def test_performance_without_candidates_makes_no_call():
    set_fake_responses()
    assert performance(make_episode([2, 2]), full_log(2), "fake:c") == []
    assert model.FAKE_CALLS == []


def test_story_single_call_with_full_log():
    ep = make_episode([2] * 20)
    set_fake_responses(reply((0, "weak opening", 0.9), (19, "weak ending", 0.5)))
    found = story(ep, full_log(20), "fake:c")
    (call,) = model.FAKE_CALLS
    assert shown(call["prompt"]) == list(range(20))
    assert call["schema"].model_json_schema()["properties"]["issues"]["maxItems"] == 10
    assert [(c.shot, c.category) for c in found] == [(0, "story"), (19, "story")]
    assert "first 3 seconds" in call["prompt"]
