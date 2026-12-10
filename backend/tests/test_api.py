import json
import subprocess
import threading
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import config, engine, main
from api.main import app
from reviewer.schema import Issue


def make_clip(path: Path, seconds: int = 2) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=red:s=160x284:r=10:d={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True, capture_output=True,
    )
    return path


@pytest.fixture
def uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    return tmp_path / "uploads"


@pytest.fixture
def clip(tmp_path):
    return make_clip(tmp_path / "clip.mp4")


@pytest.fixture
def client(uploads):
    with TestClient(app) as c:
        yield c


def upload(client, path: Path, name: str | None = None):
    with open(path, "rb") as f:
        return client.post("/api/reviews", files={"file": (name or path.name, f, "video/mp4")})


def wait_for(client, review_id, states=("done", "failed")):
    for _ in range(100):
        body = client.get(f"/api/reviews/{review_id}").json()
        if body["status"] in states:
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_success(client, clip, monkeypatch):
    seen = {}

    def fake(path):
        seen["path"] = path
        return [Issue(time=1.5, category="pacing", description="slow", severity="minor", confidence=0.4, source="x")]

    monkeypatch.setattr(engine, "run_review", fake)
    res = upload(client, clip, "../../evil name.MP4")
    assert res.status_code == 202
    review_id = res.json()["id"]
    uuid.UUID(review_id)
    body = wait_for(client, review_id)
    assert body["status"] == "done" and body["error"] is None
    assert body["duration"] == pytest.approx(2.0, abs=0.2)
    assert body["issues"] == [
        {"timecode": "0:01.5", "time": 1.5, "category": "pacing", "description": "slow", "severity": "minor"}
    ]
    assert seen["path"].name == f"{review_id}.mp4"
    assert seen["path"].parent == config.UPLOAD_DIR


def test_failure_is_generic(client, clip, monkeypatch, caplog):
    def boom(path):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(engine, "run_review", boom)
    body = wait_for(client, upload(client, clip).json()["id"])
    assert body["status"] == "failed"
    assert body["error"] == config.FAILED_MESSAGE
    assert "secret" not in json.dumps(body)
    assert "secret internal detail" in caplog.text


def test_jobs_run_one_at_a_time(client, clip, monkeypatch):
    active, peak = 0, 0
    lock = threading.Lock()

    def slow(path):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.2)
        with lock:
            active -= 1
        return []

    monkeypatch.setattr(engine, "run_review", slow)
    ids = [upload(client, clip).json()["id"] for _ in range(2)]
    assert [wait_for(client, i)["status"] for i in ids] == ["done", "done"]
    assert peak == 1


def test_bad_file_rejected(client, tmp_path, uploads):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video at all" * 100)
    res = upload(client, junk)
    assert res.status_code == 422
    wrong_type = tmp_path / "notes.txt"
    wrong_type.write_text("hello")
    assert upload(client, wrong_type).status_code == 422
    assert list(uploads.iterdir()) == []


def test_no_file_field(client):
    res = client.post("/api/reviews", files={"other": ("a.mp4", b"x", "video/mp4")})
    assert res.status_code == 422


def test_too_long_rejected(client, clip, monkeypatch, uploads):
    monkeypatch.setattr(config, "MAX_DURATION_S", 1)
    res = upload(client, clip)
    assert res.status_code == 422 and "longer" in res.json()["detail"]
    assert list(uploads.iterdir()) == []


def test_too_large_rejected(client, clip, monkeypatch, uploads):
    monkeypatch.setattr(config, "MAX_BYTES", 1000)
    res = upload(client, clip)
    assert res.status_code == 413
    assert list(uploads.iterdir()) == []


def test_unknown_and_malformed_id(client):
    unknown = uuid.uuid4()
    for suffix in ("", "/video"):
        assert client.get(f"/api/reviews/{unknown}{suffix}").status_code == 404
        assert client.get(f"/api/reviews/not-a-uuid{suffix}").status_code == 422
        assert client.get(f"/api/reviews/..%2F..%2Fetc{suffix}").status_code in (404, 422)


def test_video_range(client, clip, monkeypatch):
    monkeypatch.setattr(engine, "run_review", lambda p: [])
    review_id = upload(client, clip).json()["id"]
    wait_for(client, review_id)
    data = clip.read_bytes()
    full = client.get(f"/api/reviews/{review_id}/video")
    assert full.status_code == 200 and full.content == data
    assert full.headers["accept-ranges"] == "bytes"
    part = client.get(f"/api/reviews/{review_id}/video", headers={"Range": "bytes=10-99"})
    assert part.status_code == 206
    assert part.content == data[10:100]
    assert part.headers["content-range"] == f"bytes 10-99/{len(data)}"
    bad = client.get(f"/api/reviews/{review_id}/video", headers={"Range": f"bytes={len(data) + 5}-"})
    assert bad.status_code == 416


def test_restart_recovery(uploads, clip):
    uploads.mkdir()
    ids = {s: str(uuid.uuid4()) for s in ("queued", "running", "done")}
    for status, review_id in ids.items():
        (uploads / f"{review_id}.mp4").write_bytes(clip.read_bytes())
        (uploads / f"{review_id}.json").write_text(
            json.dumps({"id": review_id, "status": status, "duration": 2.0, "issues": [], "error": None, "video": f"{review_id}.mp4"})
        )
    with TestClient(app) as c:
        for status in ("queued", "running"):
            body = c.get(f"/api/reviews/{ids[status]}").json()
            assert body["status"] == "failed"
            assert body["error"] == "The server restarted, please upload again."
        assert c.get(f"/api/reviews/{ids['done']}").json()["status"] == "done"


def test_engine_picks_watcher_by_default_and_others_on_request(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(engine, "review_video", lambda p: calls.append(("watcher", p)) or [])
    monkeypatch.setattr(engine, "review_episode", lambda p: calls.append(("director", p)) or [])
    monkeypatch.setattr(engine, "review", lambda p: calls.append(("local", p)) or [])
    monkeypatch.delenv("REVIEW_ENGINE", raising=False)
    engine.run_review(tmp_path / "a.mp4")
    monkeypatch.setenv("REVIEW_ENGINE", "local")
    engine.run_review(tmp_path / "b.mp4")
    monkeypatch.setenv("REVIEW_ENGINE", "director")
    engine.run_review(tmp_path / "c.mp4")
    assert [c[0] for c in calls] == ["watcher", "local", "director"]
    monkeypatch.setenv("REVIEW_ENGINE", "bogus")
    with pytest.raises(ValueError, match="REVIEW_ENGINE"):
        engine.run_review(tmp_path / "d.mp4")


def test_spending_cap_shows_the_limit_message_other_model_errors_stay_generic(client, clip, monkeypatch):
    from reviewer.budget import BudgetExceeded
    from reviewer.model import ModelError

    def limit(path):
        raise BudgetExceeded("spending cap reached: $9.99 of $10.00 used")

    monkeypatch.setattr(engine, "run_review", limit)
    body = wait_for(client, upload(client, clip).json()["id"])
    assert body["status"] == "failed" and body["error"] == config.LIMIT_MESSAGE == "The review limit has been reached."

    def other(path):
        raise ModelError("ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(engine, "run_review", other)
    body = wait_for(client, upload(client, clip).json()["id"])
    assert body["error"] == config.FAILED_MESSAGE


def test_access_code_unset_allows_upload(client, clip, uploads, monkeypatch):
    monkeypatch.delenv("ACCESS_CODE", raising=False)
    monkeypatch.setattr(engine, "run_review", lambda p: [])
    assert upload(client, clip).status_code == 202


def test_access_code_right_is_accepted(client, clip, uploads, monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", "open-sesame")
    monkeypatch.setattr(engine, "run_review", lambda p: [])
    with open(clip, "rb") as f:
        r = client.post("/api/reviews", files={"file": ("clip.mp4", f, "video/mp4")}, headers={"X-Access-Code": "open-sesame"})
    assert r.status_code == 202


@pytest.mark.parametrize("headers", [{}, {"X-Access-Code": "nope"}, {"X-Access-Code": ""}])
def test_access_code_wrong_or_missing_is_401_and_saves_nothing(client, clip, uploads, monkeypatch, headers):
    monkeypatch.setenv("ACCESS_CODE", "open-sesame")
    with open(clip, "rb") as f:
        r = client.post("/api/reviews", files={"file": ("clip.mp4", f, "video/mp4")}, headers=headers)
    assert r.status_code == 401 and r.json() == {"detail": "Wrong access code."}
    assert not uploads.exists() or list(uploads.iterdir()) == []


# every test starts with no wrong guesses counted
@pytest.fixture(autouse=True)
def fresh_guard(monkeypatch):
    g = main.CodeGuard()
    monkeypatch.setattr(main, "guard", g)
    return g


def post_with(client, clip, code):
    with open(clip, "rb") as f:
        return client.post("/api/reviews", files={"file": ("clip.mp4", f, "video/mp4")}, headers={"X-Access-Code": code})


def test_three_wrong_codes_lock_everyone_out_for_a_minute(client, clip, uploads, monkeypatch, fresh_guard):
    monkeypatch.setenv("ACCESS_CODE", "open-sesame")
    monkeypatch.setattr(engine, "run_review", lambda p: [])
    now = [1000.0]
    monkeypatch.setattr(main.time, "monotonic", lambda: now[0])
    assert [post_with(client, clip, "nope").status_code for _ in range(3)] == [401, 401, 401]
    r = post_with(client, clip, "open-sesame")
    assert r.status_code == 429 and r.json() == {"detail": "Too many wrong codes. Try again in 60 seconds."}
    now[0] += 59.5
    assert post_with(client, clip, "open-sesame").status_code == 429
    now[0] += 1
    assert post_with(client, clip, "open-sesame").status_code == 202


def test_right_code_resets_the_count(client, clip, uploads, monkeypatch, fresh_guard):
    monkeypatch.setenv("ACCESS_CODE", "open-sesame")
    monkeypatch.setattr(engine, "run_review", lambda p: [])
    codes = ["nope", "nope", "open-sesame", "nope", "nope", "open-sesame"]
    assert [post_with(client, clip, c).status_code for c in codes] == [401, 401, 202, 401, 401, 202]
