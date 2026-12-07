import base64
import json

import httpx
import pytest
from pydantic import BaseModel

from reviewer import model
from reviewer.model import ModelError, ask, parse_spec, set_fake_responses


class Answer(BaseModel):
    n: int


def mock_client(monkeypatch, handler, seen: list):
    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        model, "_client", lambda timeout: httpx.Client(transport=httpx.MockTransport(respond))
    )


def test_parse_spec_splits_on_first_colon():
    assert parse_spec("ollama:qwen3-vl:30b") == ("ollama", "qwen3-vl:30b")
    assert parse_spec("openai:gemma-3-27b") == ("openai", "gemma-3-27b")
    with pytest.raises(ModelError):
        parse_spec("nocolon")


def test_model_for_env_and_default(monkeypatch):
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    assert model.model_for("judge") == "ollama:qwen3:32b"
    monkeypatch.setenv("JUDGE_MODEL", "openai:x")
    assert model.model_for("judge") == "openai:x"


def test_schema_validation_returns_model():
    set_fake_responses('{"n": 3}')
    assert ask("fake:m", "p", schema=Answer) == Answer(n=3)


def test_text_without_schema():
    set_fake_responses("hello")
    assert ask("fake:m", "p") == "hello"


def test_retry_once_with_error_then_success():
    set_fake_responses("not json", '{"n": 1}')
    assert ask("fake:m", "p", schema=Answer).n == 1
    assert len(model.FAKE_CALLS) == 2
    assert "not valid" in model.FAKE_CALLS[1]["prompt"]
    assert model.FAKE_CALLS[1]["prompt"].startswith("p")


def test_two_invalid_replies_raise():
    set_fake_responses("bad", '{"n": "x"}')
    with pytest.raises(ModelError):
        ask("fake:m", "p", schema=Answer)
    assert len(model.FAKE_CALLS) == 2


def test_unknown_provider():
    with pytest.raises(ModelError):
        ask("nope:m", "p")


def test_usage_logged_per_call():
    set_fake_responses("bad", '{"n": 1}')
    ask("fake:m", "p", schema=Answer, task="t")
    records = model.USAGE.records
    assert len(records) == 2
    assert records[0]["spec"] == "fake:m" and records[0]["task"] == "t"
    assert records[0]["cost_usd"] == 0.0 and records[0]["seconds"] >= 0
    assert model.USAGE.totals()["calls"] == 2
    model.USAGE.reset()
    assert model.USAGE.records == []


def test_ollama_payload_and_usage(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://h:1")
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_PREDICT", raising=False)
    seen: list = []
    mock_client(
        monkeypatch,
        lambda r: httpx.Response(
            200, json={"message": {"content": '{"n": 2}'}, "prompt_eval_count": 7, "eval_count": 3}
        ),
        seen,
    )
    out = ask("ollama:qwen3-vl:30b", "hi", system="sys", images=[b"\xff\xd8x"], schema=Answer)
    assert out.n == 2
    req = seen[0]
    assert str(req.url) == "http://h:1/api/chat"
    body = json.loads(req.content)
    assert body["model"] == "qwen3-vl:30b"
    assert body["stream"] is False
    assert body["keep_alive"] == "10m"
    assert body["options"] == {"temperature": 0.0, "num_ctx": 32768, "num_predict": 4096}
    assert body["format"] == Answer.model_json_schema()
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1]["images"] == [base64.b64encode(b"\xff\xd8x").decode()]
    assert model.USAGE.records[0]["tokens_in"] == 7
    assert model.USAGE.records[0]["tokens_out"] == 3


def test_openai_payload(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://h:2/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    seen: list = []
    mock_client(
        monkeypatch,
        lambda r: httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"n": 5}'}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        ),
        seen,
    )
    out = ask("openai:gemma-3-27b", "hi", images=[b"img"], schema=Answer, temperature=0.2)
    assert out.n == 5
    req = seen[0]
    assert str(req.url) == "http://h:2/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer k"
    body = json.loads(req.content)
    assert body["temperature"] == 0.2
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == Answer.model_json_schema()
    url = body["messages"][0]["content"][1]["image_url"]["url"]
    assert url == "data:image/jpeg;base64," + base64.b64encode(b"img").decode()
    assert model.USAGE.records[0]["tokens_in"] == 4


def test_http_error_becomes_model_error(monkeypatch):
    mock_client(monkeypatch, lambda r: httpx.Response(500), [])
    with pytest.raises(ModelError):
        ask("ollama:m", "hi")
