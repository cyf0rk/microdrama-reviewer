import base64
import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

import httpx
import pytest

from reviewer import budget, director, gemini, model, watcher
from reviewer.budget import BudgetExceeded
from reviewer.model import USAGE, ModelError, PaidModelError
from tests.test_director import make_episode

KEY = "AIza-test-key-not-real"


def clip(path: Path, seconds=2) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s=320x1000:r=10:d={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-pix_fmt", "yuv420p", "-shortest", str(path),
        ],
        check=True,
    )
    return path


def answer(*notes, consistency=(), reason="STOP", text=None, tin=1000, tout=300, thoughts=200):
    body = text if text is not None else json.dumps(
        {
            "issues": [
                {"shot": s, "moment": m, "category": "audio", "description": f"d{s}", "severity": "minor"} for s, m in notes
            ],
            "consistency": [
                {"shot": s, "moment": "start", "category": "continuity", "description": f"c{s}", "severity": "minor"}
                for s in consistency
            ],
        }
    )
    half = len(body) // 2
    chunks = [
        {"candidates": [{"content": {"parts": [{"text": "ignored", "thought": True}, {"text": body[:half]}]}}],
         "usageMetadata": {"promptTokenCount": tin, "candidatesTokenCount": 1}},
        {"candidates": [{"finishReason": reason, "content": {"parts": [{"text": body[half:]}]}}],
         "usageMetadata": {"promptTokenCount": tin, "candidatesTokenCount": tout, "thoughtsTokenCount": thoughts}},
    ]
    return "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks)


class Net:
    """Replaces the HTTP client, records requests, answers from a script"""

    def __init__(self, monkeypatch, response=None, error=None):
        self.requests: list[httpx.Request] = []
        self.response, self.error = response, error
        net = self

        def handler(request):
            net.requests.append(request)
            if net.error:
                raise net.error
            return net.response

        monkeypatch.setattr(model, "_client", lambda timeout: httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout))

    def json(self, i=0):
        return json.loads(self.requests[i].content)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.delenv("WATCHER_FPS", raising=False)
    monkeypatch.delenv("WATCHER_MODEL", raising=False)


@pytest.fixture
def setup(env, monkeypatch, tmp_path):
    state = {"episode": make_episode(), "proxies": []}
    monkeypatch.setattr(watcher, "prepare", lambda p: state["episode"])
    real = watcher.make_proxy

    def spy(src, out):
        state["proxies"].append(out)
        real(src, out)

    monkeypatch.setattr(watcher, "make_proxy", spy)
    state["video"] = clip(tmp_path / "v.mp4")
    return state


def ok(*a, **kw):
    return httpx.Response(200, text=answer(*a, **kw))


def ledger(pool=None) -> float:
    return json.loads((pool or budget.GEMINI_LEDGER).read_text())["total_usd"]


def test_request_shape(setup, monkeypatch):
    net = Net(monkeypatch, ok())
    monkeypatch.setenv("WATCHER_FPS", "2")
    watcher.review_video(setup["video"])
    (req,) = net.requests
    assert str(req.url) == gemini.URL.format(name="gemini-3.1-pro-preview") and KEY not in str(req.url)
    assert req.headers["x-goog-api-key"] == KEY
    body = net.json()
    video, text = body["contents"][0]["parts"]
    assert video["inlineData"]["mimeType"] == "video/mp4" and video["videoMetadata"] == {"fps": 2.0}
    assert len(base64.b64decode(video["inlineData"]["data"])) > 1000
    assert "watching one whole episode as a video" in text["text"]
    assert body["systemInstruction"]["parts"] == [{"text": director.SYSTEM}]
    config = body["generationConfig"]
    assert config["maxOutputTokens"] == watcher.MAX_OUTPUT_TOKENS and config["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"]["additionalProperties"] is False
    assert set(config["responseJsonSchema"]["properties"]) == {"issues", "consistency"}
    assert KEY not in req.content.decode()


def test_default_fps_is_two_and_bad_fps_refuses(setup, monkeypatch):
    net = Net(monkeypatch, ok())
    watcher.review_video(setup["video"])
    assert net.json()["contents"][0]["parts"][0]["videoMetadata"]["fps"] == 2.0
    for bad in ["0", "25", "x", "-1"]:
        monkeypatch.setenv("WATCHER_FPS", bad)
        with pytest.raises(ModelError, match="WATCHER_FPS"):
            watcher.review_video(setup["video"])
    assert len(net.requests) == 1


def test_proxy_is_small_keeps_audio_and_is_deleted(setup, monkeypatch):
    seen = {}
    real = watcher.make_proxy

    def spy(src, out):
        real(src, out)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,height,nb_frames:format=duration",
             "-of", "json", str(out)], capture_output=True, check=True,
        )
        seen.update(json.loads(probe.stdout))
        seen["path"] = out

    monkeypatch.setattr(watcher, "make_proxy", spy)
    Net(monkeypatch, ok())
    watcher.review_video(setup["video"])
    streams = {s["codec_type"]: s for s in seen["streams"]}
    assert streams["video"]["height"] == 720 and "audio" in streams
    assert streams["video"]["nb_frames"] == "20" and abs(float(seen["format"]["duration"]) - 2.0) < 0.2
    assert not seen["path"].exists() and not seen["path"].parent.exists()


def test_proxy_is_deleted_when_the_call_fails(setup, monkeypatch):
    Net(monkeypatch, httpx.Response(500, json={"error": {"status": "INTERNAL"}}))
    with pytest.raises(ModelError, match="500"):
        watcher.review_video(setup["video"])
    (proxy,) = setup["proxies"]
    assert not proxy.exists() and not proxy.parent.exists()


def test_time_mapping_caps_and_sources(setup, monkeypatch):
    setup["episode"] = make_episode(lengths={1: 20.0})
    notes = [(99, "start"), (1, "end"), (1, "start"), (0, "middle")] + [(0, "start")] * 30
    Net(monkeypatch, ok(*notes, consistency=[0] * 9))
    issues = watcher.review_video(setup["video"])
    # 20 issues taken from the list, the unknown shot among them dropped, then 6 consistency
    assert sum(i.source == "watcher" for i in issues) == 19
    assert sum(i.source == "consistency" for i in issues) == 6
    times = [i.time for i in issues]
    assert times == sorted(times)
    assert {5.0, 12.0, 28.0} <= {round(t, 3) for t in times}


def test_black_shots_are_dropped_and_no_shots_means_no_call(setup, monkeypatch):
    setup["episode"] = make_episode(black=(2,))
    net = Net(monkeypatch, ok((2, "start"), (3, "start")))
    issues = watcher.review_video(setup["video"])
    assert [i.description for i in issues] == ["d3"]
    assert "SHOT 2 " not in net.json()["contents"][0]["parts"][1]["text"]
    setup["episode"] = make_episode(n=1, black=(0,))
    assert watcher.review_video(setup["video"]) == []
    assert len(net.requests) == 1


def test_prompt_has_shots_audio_and_no_false_claims(setup, monkeypatch):
    net = Net(monkeypatch, ok())
    watcher.review_video(setup["video"])
    text = net.json()["contents"][0]["parts"][1]["text"]
    assert 'SHOT 0 [0:00.0 to 0:10.0, 10.0s] dialogue: "hello"' in text
    assert "SHOT 1 [0:10.0 to 0:20.0, 10.0s] no dialogue" in text
    for word in ["intonation", "music", "lip-sync", "give at most 20 notes", "at most 6 separate notes"]:
        assert word in text
    for word in ["contact sheet", "cannot hear", "images", "{"]:
        assert word not in text


def test_director_prompt_is_unchanged():
    # pinned from the text director sent before the parts were split out for the watcher
    prompt = director.PROMPT.format(shots="SHOTS", limit=20, consistency_limit=6)
    assert hashlib.sha256(prompt.encode()).hexdigest() == "63fb519d5363fb78fb78ed9335c94f46bb532be008e04da9bf935d12cfb33553"
    assert hashlib.sha256(director.SYSTEM.encode()).hexdigest() == "4bda1980933fcc0726d8b66840936f22c17f7869404c5fabc877fb0626038e01"


def test_model_comes_from_argument_env_or_default(setup, monkeypatch):
    net = Net(monkeypatch, ok())
    watcher.review_video(setup["video"])
    monkeypatch.setenv("WATCHER_MODEL", "gemini:other-model")
    with pytest.raises(ModelError, match="no price"):
        watcher.review_video(setup["video"])
    watcher.review_video(setup["video"], "gemini:gemini-3.8-flash")
    assert len(net.requests) == 2
    with pytest.raises(ModelError, match="only supports gemini"):
        watcher.review_video(setup["video"], "anthropic:claude-opus-5-5")


def test_missing_key_refuses_before_any_work(setup, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(model, "load_dotenv", lambda: None, raising=False)
    net = Net(monkeypatch, ok())
    with pytest.raises(ModelError, match="GEMINI_API_KEY"):
        watcher.review_video(setup["video"])
    assert net.requests == [] and setup["proxies"] == [] and not budget.GEMINI_LEDGER.exists()


def test_cost_is_settled_to_actual_usage_and_recorded(setup, monkeypatch):
    Net(monkeypatch, ok(tin=10000, tout=1000, thoughts=2000))
    monkeypatch.setattr(gemini, "date", type("D", (date,), {"today": staticmethod(lambda: date(2026, 12, 7))}))
    watcher.review_video(setup["video"])
    expected = (10000 * 2.5 + 3000 * 15.0) / 1e6
    assert ledger() == pytest.approx(expected)
    assert USAGE.totals()["cost_usd"] == pytest.approx(expected)
    assert USAGE.records[0]["task"] == "watcher" and USAGE.records[0]["tokens_out"] == 3000


@pytest.mark.parametrize(
    "reason,word", [("MAX_TOKENS", "cut off"), ("SAFETY", "blocked"), ("STOP", "empty")]
)
def test_blocked_truncated_and_empty_are_errors_that_still_cost(setup, monkeypatch, reason, word):
    text = "" if word == "empty" else "{}"
    Net(monkeypatch, httpx.Response(200, text=answer(reason=reason, text=text, tin=1000, tout=100, thoughts=0)))
    with pytest.raises(PaidModelError, match=word):
        watcher.review_video(setup["video"])
    cost = (1000 * 2.5 + 100 * 15.0) / 1e6
    assert USAGE.totals()["cost_usd"] == pytest.approx(cost)
    assert ledger() == pytest.approx(cost)


def test_invalid_json_is_an_error_without_a_second_call(setup, monkeypatch):
    net = Net(monkeypatch, ok(text="not json"))
    with pytest.raises(ModelError, match="invalid JSON"):
        watcher.review_video(setup["video"])
    assert len(net.requests) == 1 and USAGE.totals()["calls"] == 1


def test_timeout_keeps_the_reservation_and_never_retries(setup, monkeypatch):
    net = Net(monkeypatch, error=httpx.ReadTimeout("slow", request=httpx.Request("POST", gemini.URL)))
    with pytest.raises(ModelError, match="ReadTimeout") as err:
        watcher.review_video(setup["video"])
    assert len(net.requests) == 1
    assert ledger() >= watcher.MAX_OUTPUT_TOKENS * 15.0 / 1e6
    assert USAGE.totals()["calls"] == 0 and KEY not in str(err.value)


def test_server_error_keeps_reservation_but_client_error_releases_it(setup, monkeypatch):
    Net(monkeypatch, httpx.Response(500, text="broken"))
    with pytest.raises(ModelError, match="500"):
        watcher.review_video(setup["video"])
    kept = ledger()
    assert kept > 0
    Net(monkeypatch, httpx.Response(400, json={"error": {"status": f"INVALID_ARGUMENT {KEY}"[:20]}}))
    with pytest.raises(ModelError, match="400") as err:
        watcher.review_video(setup["video"])
    assert ledger() == pytest.approx(kept) and KEY not in str(err.value)
    Net(monkeypatch, httpx.Response(503, json={"error": {"code": "service_unavailable"}}))
    with pytest.raises(ModelError, match="503 .service_unavailable"):
        watcher.review_video(setup["video"])
    assert ledger() == pytest.approx(kept)


def test_cap_refuses_before_any_request(setup, monkeypatch):
    net = Net(monkeypatch, ok())
    monkeypatch.setenv("MAX_GEMINI_USD", "0.01")
    with pytest.raises(BudgetExceeded, match="MAX_GEMINI_USD"):
        watcher.review_video(setup["video"])
    assert net.requests == []


def test_default_gemini_cap_is_five_dollars_and_bad_value_refuses(monkeypatch):
    assert budget.gemini_cap_usd() == 5.0
    monkeypatch.setenv("MAX_GEMINI_USD", "nonsense")
    with pytest.raises(ModelError, match="MAX_GEMINI_USD"):
        budget.gemini_cap_usd()


def test_the_two_ledgers_are_independent(setup, monkeypatch):
    Net(monkeypatch, ok())
    monkeypatch.setenv("MAX_SPEND_USD", "0")
    watcher.review_video(setup["video"])
    assert not budget.LEDGER.exists() and ledger() > 0
    # a full gemini ledger does not block the other pool and the other way round
    budget.GEMINI_LEDGER.write_text(json.dumps({"total_usd": 5.0}))
    monkeypatch.setenv("MAX_SPEND_USD", "10")
    budget.reserve(1.0)
    with pytest.raises(BudgetExceeded):
        budget.reserve(0.01, budget.GEMINI_POOL)
    assert ledger(budget.LEDGER) == pytest.approx(1.0) and ledger() == pytest.approx(5.0)


def test_corrupt_gemini_ledger_refuses(setup, monkeypatch):
    net = Net(monkeypatch, ok())
    budget.GEMINI_LEDGER.parent.mkdir(parents=True)
    budget.GEMINI_LEDGER.write_text("junk")
    with pytest.raises(ModelError, match="corrupt"):
        watcher.review_video(setup["video"])
    assert net.requests == []


def test_price_depends_on_the_date():
    assert gemini.prices("gemini-3.8-flash", date(2026, 12, 31)) == (0.75, 3.75)
    assert gemini.prices("gemini-3.8-flash", date(2027, 1, 1)) == (1.50, 7.50)
    assert gemini.prices("gemini-3.1-pro-preview", date(2026, 12, 31)) == (2.50, 15.0)
    assert gemini.prices("gemini-3.1-pro-preview", date(2027, 1, 1)) == (2.50, 15.0)
    with pytest.raises(ModelError, match="no price"):
        gemini.prices("gemini-9", date(2026, 12, 31))


def test_worst_case_rounds_up_and_includes_max_output():
    price = (0.75, 3.75)
    one = gemini.worst_case_usd(price, "", "", 180, 1, 32000)
    media = (180 * 280 + 180 * 32) * 1.1
    assert one == pytest.approx(((media + 2000) * 0.75 + 32000 * 3.75) / 1e6, rel=1e-3)
    assert gemini.worst_case_usd(price, "", "", 180.2, 1, 32000) > one
    assert gemini.worst_case_usd(price, "", "", 180, 2, 32000) > one


def test_oversized_video_fails_clearly_without_reserving(env, monkeypatch):
    net = Net(monkeypatch, ok())
    with pytest.raises(ModelError, match="Files API"):
        gemini.generate("gemini-3.8-flash", "p", "s", b"\0" * 16_000_000, 10, 1, director._Reply, 5, 100)
    assert net.requests == [] and not budget.GEMINI_LEDGER.exists()
