from evals.dataset import Note
from evals.match import match
from evals.random_baseline import random_expectation
from reviewer.schema import Issue


def issue(t: float) -> Issue:
    return Issue(time=t, category="story", description="d", severity="minor")


def test_one_to_one_two_issues_one_note():
    result = match([issue(10.0), issue(11.0)], [Note(10.5, "n")])
    assert len(result.pairs) == 1
    assert len(result.extra_issues) == 1
    assert result.recall == 1.0
    assert result.precision == 0.5


def test_one_to_one_two_notes_one_issue():
    result = match([issue(10.0)], [Note(9.0, "a"), Note(10.4, "b")])
    assert len(result.pairs) == 1
    assert result.pairs[0][1].text == "b"
    assert len(result.missed_notes) == 1


def test_greedy_prefers_smallest_dt():
    result = match([issue(10.0), issue(12.0)], [Note(11.0, "a"), Note(14.5, "b")], tol=3.0)
    by_note = {n.text: i.time for i, n, _ in result.pairs}
    assert by_note == {"a": 10.0, "b": 12.0}


def test_tolerance_edge():
    assert len(match([issue(13.0)], [Note(10.0, "n")], tol=3.0).pairs) == 1
    assert len(match([issue(13.01)], [Note(10.0, "n")], tol=3.0).pairs) == 0


def test_judge_rejection():
    result = match([issue(10.0)], [Note(10.0, "n")], judge=lambda i, n: False)
    assert result.pairs == []
    assert result.judged
    assert len(result.missed_notes) == 1


def test_judge_accepts_fallback_pair():
    notes = [Note(10.0, "no"), Note(11.0, "yes")]
    result = match([issue(10.0)], notes, judge=lambda i, n: n.text == "yes")
    assert [n.text for _, n, _ in result.pairs] == ["yes"]


def test_precision_zero_issues():
    result = match([], [Note(1.0, "n")])
    assert result.precision == 0
    assert result.recall == 0
    assert not result.judged


def test_mean_abs_dt():
    result = match([issue(10.0), issue(21.0)], [Note(11.0, "a"), Note(20.0, "b")])
    assert result.mean_abs_dt == 1.0


def test_random_expectation_reproducible():
    notes = [Note(10.0, "a"), Note(40.0, "b")]
    a = random_expectation(notes, 60.0, 5, 3.0, trials=200, seed=1)
    b = random_expectation(notes, 60.0, 5, 3.0, trials=200, seed=1)
    c = random_expectation(notes, 60.0, 5, 3.0, trials=200, seed=2)
    assert a == b
    assert a != c
