import json
import re
import subprocess
from pathlib import Path

import pytest

from reviewer import episode as episode_mod
from reviewer import model
from reviewer.detectors import Candidate
from reviewer.episode import Episode
from reviewer.model import set_fake_responses
from reviewer.pipeline import rank, review, review_detectors
from reviewer.shots import Shot
from reviewer.transcript import Line, Word


def make_episode(durations) -> Episode:
    shots, t = [], 0.0
    for i, d in enumerate(durations):
        shots.append(Shot(index=i, start=t, end=t + d, motion=1.0, brightness=90.0, is_black=False))
        t += d
    return Episode(duration=t, has_audio=False, shots=shots, lines=[])


WORDS = ["lantern", "teapot", "violin", "glacier", "harbour", "walnut", "compass", "orchard", "saddle"]


def cand(shot, category="clarity", score=0.5, text=None, source=None) -> Candidate:
    # distinct wording so the near-duplicate text rule never fires by accident
    words = [WORDS[(shot * 3 + len(category) + k * 5) % len(WORDS)] for k in range(3)]
    return Candidate(
        shot=shot, category=category, severity="minor", score=score,
        description=text or f"{category[::-1]} {' '.join(words)} {shot * 977}", source=source or category,
    )


def test_rank_dedupes_adjacent_same_category_keeping_best():
    ep = make_episode([10] * 6)
    issues = rank([cand(2, score=0.4), cand(3, score=0.9), cand(5, score=0.3)], ep)
    assert [(i.confidence, i.time) for i in issues] == [(0.9, 31.0), (0.3, 51.0)]


def test_rank_dedupes_near_identical_text_across_categories():
    ep = make_episode([10] * 6)
    a = cand(0, "clarity", 0.6, "It is unclear who the man in the doorway is")
    b = cand(4, "story", 0.8, "It is unclear who the man in the doorway is.")
    (issue,) = rank([a, b], ep)
    assert issue.category == "clarity"


def test_rank_caps_by_minutes_and_two_per_shot(monkeypatch):
    ep = make_episode([10] * 6)
    many = [cand(i, c, 0.5 + i / 100) for i in (0, 2, 4) for c in ("clarity", "story", "pacing")]
    issues = rank(many, ep)
    assert len(issues) == 6
    per_shot = {}
    for i in issues:
        per_shot[i.time] = per_shot.get(i.time, 0) + 1
    assert max(per_shot.values()) == 2
    monkeypatch.setenv("ISSUES_PER_MINUTE", "2")
    assert len(rank(many, ep)) == 2


def test_rank_time_rule_source_confidence_and_order(monkeypatch):
    monkeypatch.setenv("ISSUES_PER_MINUTE", "60")
    ep = make_episode([2, 8, 2])
    issues = rank([cand(2, "story", 0.7), cand(1, "pacing", 0.6), cand(0, "clarity", 0.5)], ep)
    assert [i.time for i in issues] == [1.0, 3.0, 11.0]
    assert [(i.source, i.confidence) for i in issues] == [("clarity", 0.5), ("pacing", 0.6), ("story", 0.7)]


def make_video(path: Path) -> Path:
    args = ["ffmpeg", "-v", "error", "-y"]
    for color in ("red", "blue", "green"):
        args += ["-f", "lavfi", "-i", f"color=c={color}:s=160x284:r=10:d=2"]
    args += [
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    subprocess.run(args, check=True, capture_output=True)
    return path


def respond(prompt: str) -> str:
    if "contact sheet" in prompt:
        numbers = [int(n) for n in re.findall(r"^SHOT (\d+):", prompt, re.M)]
        return json.dumps(
            {
                "notes": [
                    {
                        "shot": n, "framing": "wide", "subject": "a room", "people": [], "face_visible": False,
                        "view": "none", "location": "room", "action": "nothing", "expression": "",
                        "visible_text": "", "focal_point_clear": True, "oddities": "",
                    }
                    for n in numbers
                ]
            }
        )
    numbers = re.findall(r"^SHOT (\d+) \[", prompt, re.M)
    if "weak opening" in prompt:
        return json.dumps({"issues": [{"shot": int(numbers[-1]), "description": "the ending has no hook for the next episode", "confidence": 0.8}]})
    if "Judge the acting" in prompt:
        return json.dumps({"issues": [{"shot": int(numbers[0]), "description": "the calm face does not fit the shouted line", "confidence": 0.7}]})
    return json.dumps({"issues": [{"shot": int(numbers[0]), "description": "viewer cannot tell who is speaking", "confidence": 0.9}]})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DETECTOR_MODEL", "fake:d")
    monkeypatch.setenv("CRITIC_MODEL", "fake:c")
    monkeypatch.setenv("ISSUES_PER_MINUTE", "60")
    line = Line(start=0.5, end=1.5, text="hello", words=[Word(start=0.5, end=1.5, text="hello", probability=0.9)])
    monkeypatch.setattr(episode_mod, "transcribe", lambda p: [line])
    set_fake_responses(*[respond] * 30)
    return make_video(tmp_path / "v.mp4")


def test_pipeline_end_to_end(setup):
    issues = review(setup)
    assert issues and len(issues) <= 6
    assert [i.time for i in issues] == sorted(i.time for i in issues)
    assert all(0 <= i.time <= 6.0 and i.source and i.confidence is not None for i in issues)
    assert {"clarity", "story", "shot_choice"} <= {i.source for i in issues}
    tasks = {r["task"] for r in model.USAGE.records}
    assert {"shotlog", "clarity", "performance", "story"} <= tasks


def test_review_detectors_subset_and_unknown_name(setup):
    issues = review_detectors(setup, ["shot_choice"])
    assert {i.source for i in issues} == {"shot_choice"}
    assert {r["task"] for r in model.USAGE.records} == {"shotlog"}
    with pytest.raises(ValueError):
        review_detectors(setup, ["nope"])
