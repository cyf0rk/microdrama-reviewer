import json
import sys
from pathlib import Path

import pytest

from evals import run
from evals.dataset import Note, Unit
from reviewer.model import ModelError
from reviewer.schema import Issue


def test_failed_system_recorded_and_run_continues(tmp_path, monkeypatch, capsys):
    units = [
        Unit("s", "e1", 1, tmp_path / "a.mp4", [Note(5.0, "n")], "dev"),
        Unit("s", "e2", 1, tmp_path / "b.mp4", [Note(5.0, "n")], "dev"),
    ]

    def system(unit: Unit) -> list[Issue]:
        if unit.episode == "e1":
            raise ModelError("boom")
        return [Issue(time=5.0, category="story", description="d", severity="minor")]

    monkeypatch.setattr(run, "load_units", lambda *a, **k: units)
    monkeypatch.setattr(run, "video_duration", lambda p: 20.0)
    monkeypatch.setattr(run, "make_systems", lambda args: {"random": system})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["evals", "--split", "dev"])
    run.main()

    out = capsys.readouterr().out
    assert "FAILED" in out and "boom" in out
    saved = json.loads(next(Path("runs").glob("*_random_dev.json")).read_text())
    failed, ok = saved["units"]
    assert failed["failed"] and failed["issues"] == 0 and failed["notes"] == 1
    assert ok["matched"] == 1
    assert saved["totals"]["failed_units"] == 1
    assert saved["totals"]["notes"] == 2
    assert saved["judged"] is False
    assert {"calls", "tokens_in", "tokens_out", "seconds", "cost_usd"} <= saved["usage"].keys()


def test_by_source_counts_in_rows_and_totals(tmp_path, monkeypatch, capsys):
    units = [Unit("s", "e1", 1, tmp_path / "a.mp4", [Note(5.0, "n")], "dev")]

    def system(unit: Unit) -> list[Issue]:
        return [
            Issue(time=5.0, category="story", description="d", severity="minor", source="story"),
            Issue(time=15.0, category="pacing", description="d", severity="minor", source="pacing"),
        ]

    monkeypatch.setattr(run, "load_units", lambda *a, **k: units)
    monkeypatch.setattr(run, "video_duration", lambda p: 20.0)
    monkeypatch.setattr(run, "make_systems", lambda args: {"random": system})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["evals", "--split", "dev"])
    run.main()

    assert "pacing 0/1, story 1/1" in capsys.readouterr().out
    saved = json.loads(next(Path("runs").glob("*_random_dev.json")).read_text())
    assert saved["totals"]["by_source"] == {"story": {"issues": 1, "hits": 1}, "pacing": {"issues": 1, "hits": 0}}


def test_unknown_detector_is_rejected(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evals", "--split", "dev", "--detectors", "clarity,nope"])
    with pytest.raises(SystemExit):
        run.main()


def test_director_system_uses_review_episode(tmp_path, monkeypatch):
    import argparse

    seen = []
    monkeypatch.setattr(run, "review_episode", lambda p: seen.append(p) or [])
    system = run.make_systems(argparse.Namespace())["director"]
    unit = Unit("s", "e1", 1, tmp_path / "a.mp4", [Note(5.0, "n")], "dev")
    assert system(unit) == [] and seen == [tmp_path / "a.mp4"]
