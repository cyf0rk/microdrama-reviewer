from evals.dataset import Note
from evals.judge import make_judge
from reviewer import model
from reviewer.model import set_fake_responses
from reviewer.schema import Issue


def issue(desc: str = "d") -> Issue:
    return Issue(time=1.0, category="story", description=desc, severity="minor")


def test_cache_avoids_second_call_and_persists(tmp_path):
    cache = tmp_path / "judge_cache.json"
    set_fake_responses('{"same": true, "reason": "r"}')
    judge = make_judge("fake:j", cache)
    assert judge(issue(), Note(1.0, "note")) is True
    assert judge(issue(), Note(1.0, "note")) is True
    assert len(model.FAKE_CALLS) == 1

    set_fake_responses()
    assert make_judge("fake:j", cache)(issue(), Note(1.0, "note")) is True
    assert model.FAKE_CALLS == []


def test_different_inputs_miss_cache(tmp_path):
    set_fake_responses('{"same": true, "reason": "r"}', '{"same": false, "reason": "r"}')
    judge = make_judge("fake:j", tmp_path / "c.json")
    assert judge(issue("a"), Note(1.0, "n")) is True
    assert judge(issue("b"), Note(1.0, "n")) is False
    assert len(model.FAKE_CALLS) == 2
