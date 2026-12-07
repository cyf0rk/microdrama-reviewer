import io
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image
from pydantic import BaseModel

from reviewer import budget, model
from reviewer.budget import BudgetExceeded
from reviewer.model import USAGE, ModelError, PaidModelError, ask


class Answer(BaseModel):
    n: int
    title: str = "x"


def jpeg(w=64, h=48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "gray").save(buf, "JPEG")
    return buf.getvalue()


class FakeSDK:
    """Stands in for the anthropic package, with the same error hierarchy"""

    class AnthropicError(Exception):
        pass

    class APIError(AnthropicError):
        pass

    class APIConnectionError(APIError):
        pass

    class APITimeoutError(APIConnectionError):
        pass

    class APIStatusError(APIError):
        def __init__(self, status_code):
            super().__init__(f"status {status_code}")
            self.status_code = status_code
            self.type = "api_error"

    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error
        self.client_kwargs: list[dict] = []
        self.requests: list[dict] = []

    def Anthropic(self, **kwargs):
        self.client_kwargs.append(kwargs)
        sdk = self

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                if sdk.error:
                    raise sdk.error
                return sdk.reply

        class Messages:
            def stream(self, **request):
                sdk.requests.append(request)
                return Stream()

        return SimpleNamespace(messages=Messages())


def message(text='{"n": 1}', stop="end_turn", tokens_in=1000, tokens_out=500, **usage):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)] if text is not None else [],
        stop_reason=stop,
        usage=SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out, **usage),
    )


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")


def install(monkeypatch, **kw) -> FakeSDK:
    sdk = FakeSDK(**kw)
    monkeypatch.setattr(model, "_sdk", lambda: sdk)
    return sdk


def ledger_total() -> float:
    return json.loads(budget.LEDGER.read_text())["total_usd"]


def test_request_shape(env, monkeypatch):
    sdk = install(monkeypatch, reply=message())
    out = ask(
        "anthropic:claude-opus-5-5", "the prompt", system="the system", images=[jpeg(), jpeg()],
        schema=Answer, effort="high", max_tokens=1234, timeout=77,
    )
    assert out == Answer(n=1)
    assert sdk.client_kwargs == [{"api_key": "sk-test-not-real", "max_retries": 0, "timeout": 77}]
    (req,) = sdk.requests
    assert req["model"] == "claude-opus-5-5" and req["max_tokens"] == 1234 and req["system"] == "the system"
    assert "temperature" not in req
    blocks = req["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["image", "image", "text"]
    assert blocks[0]["source"]["media_type"] == "image/jpeg" and blocks[2]["text"] == "the prompt"
    cfg = req["output_config"]
    assert cfg["effort"] == "high" and cfg["format"]["type"] == "json_schema"
    schema = cfg["format"]["schema"]
    assert schema["additionalProperties"] is False and "title" in schema["properties"]
    assert "title" not in schema["properties"]["n"]


def test_strict_schema_keeps_property_named_like_a_keyword_and_drops_array_limits():
    out = model._strict_schema(
        {"type": "object", "title": "T", "properties": {"title": {"type": "array", "maxItems": 3, "items": {"type": "string"}}}}
    )
    assert out == {
        "type": "object", "additionalProperties": False,
        "properties": {"title": {"type": "array", "items": {"type": "string"}}},
    }


def test_cost_recorded_in_usage_and_ledger(env, monkeypatch):
    install(monkeypatch, reply=message(tokens_in=1000, tokens_out=500, cache_read_input_tokens=2000, cache_creation_input_tokens=None))
    ask("anthropic:claude-opus-5-5", "p", schema=Answer, task="t")
    expected = (1000 * 4.0 + 500 * 20.0 + 2000 * 0.20) / 1e6
    totals = USAGE.totals()
    assert totals["cost_usd"] == pytest.approx(expected)
    assert totals["tokens_in"] == 3000 and totals["tokens_out"] == 500
    assert ledger_total() == pytest.approx(expected)


def test_missing_key_is_a_clear_error_and_nothing_is_spent(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(model, "load_dotenv", lambda: None, raising=False)
    sdk = install(monkeypatch, reply=message())
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY"):
        ask("anthropic:claude-opus-5-5", "p")
    assert sdk.requests == [] and not budget.LEDGER.exists()


def test_unknown_model_has_no_price(env, monkeypatch):
    sdk = install(monkeypatch, reply=message())
    with pytest.raises(ModelError, match="no price"):
        ask("anthropic:claude-unknown", "p")
    assert sdk.requests == []


@pytest.mark.parametrize("stop,word", [("refusal", "declined"), ("max_tokens", "cut off")])
def test_refusal_and_truncation_are_errors_but_still_cost(env, monkeypatch, stop, word):
    install(monkeypatch, reply=message(text='{"n": 1', stop=stop, tokens_in=1000, tokens_out=500))
    with pytest.raises(PaidModelError, match=word):
        ask("anthropic:claude-opus-5-5", "p", schema=Answer)
    assert USAGE.totals()["cost_usd"] == pytest.approx(0.014)
    assert ledger_total() == pytest.approx(0.014)


def test_empty_reply_is_an_error(env, monkeypatch):
    install(monkeypatch, reply=message(text=None))
    with pytest.raises(ModelError, match="no usable reply"):
        ask("anthropic:claude-opus-5-5", "p")


def test_cap_refuses_before_any_call(env, monkeypatch):
    sdk = install(monkeypatch, reply=message())
    monkeypatch.setenv("MAX_SPEND_USD", "0.01")
    with pytest.raises(BudgetExceeded):
        ask("anthropic:claude-opus-5-5", "p", max_tokens=16000)
    assert sdk.requests == []


def test_cap_counts_what_is_already_spent(env, monkeypatch):
    install(monkeypatch, reply=message())
    monkeypatch.setenv("MAX_SPEND_USD", "1")
    budget.LEDGER.parent.mkdir(parents=True)
    budget.LEDGER.write_text(json.dumps({"total_usd": 0.99}))
    with pytest.raises(BudgetExceeded):
        ask("anthropic:claude-opus-5-5", "p", max_tokens=2000)


def test_default_cap_is_ten_dollars(monkeypatch):
    assert budget.cap_usd() == 10.0
    monkeypatch.setenv("MAX_SPEND_USD", "nonsense")
    with pytest.raises(ModelError, match="MAX_SPEND_USD"):
        budget.cap_usd()


def test_reservation_is_kept_when_the_outcome_is_unknown(env, monkeypatch):
    sdk = install(monkeypatch)
    sdk.error = FakeSDK.APITimeoutError("timed out")
    with pytest.raises(ModelError, match="APITimeoutError"):
        ask("anthropic:claude-opus-5-5", "p", max_tokens=1000)
    # at least the worst case output, nothing was settled down to zero
    assert ledger_total() >= 1000 * 20.0 / 1e6
    assert USAGE.totals()["calls"] == 0


def test_server_error_keeps_reservation_but_client_error_releases_it(env, monkeypatch):
    install(monkeypatch, error=FakeSDK.APIStatusError(529))
    with pytest.raises(ModelError, match="529"):
        ask("anthropic:claude-opus-5-5", "p", max_tokens=1000)
    kept = ledger_total()
    assert kept > 0
    install(monkeypatch, error=FakeSDK.APIStatusError(400))
    with pytest.raises(ModelError, match="400"):
        ask("anthropic:claude-opus-5-5", "p", max_tokens=1000)
    assert ledger_total() == pytest.approx(kept)


def test_corrupt_ledger_refuses_and_is_left_alone(env, monkeypatch):
    sdk = install(monkeypatch, reply=message())
    budget.LEDGER.parent.mkdir(parents=True)
    for bad in ["not json", "{}", '{"total_usd": "1"}', '{"total_usd": -1}', '{"total_usd": NaN}', "[]", ""]:
        budget.LEDGER.write_text(bad)
        with pytest.raises(ModelError, match="corrupt"):
            ask("anthropic:claude-opus-5-5", "p")
        assert budget.LEDGER.read_text() == bad
    assert sdk.requests == []


def test_concurrent_reservations_cannot_exceed_the_cap(monkeypatch):
    monkeypatch.setenv("MAX_SPEND_USD", "5")
    granted, refused = [], []
    gate = threading.Barrier(24)

    def worker():
        gate.wait()
        try:
            budget.reserve(1.0)
            granted.append(1)
        except BudgetExceeded:
            refused.append(1)

    threads = [threading.Thread(target=worker) for _ in range(24)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(granted) == 5 and len(refused) == 19
    assert ledger_total() == pytest.approx(5.0)


def test_settle_replaces_the_reservation_with_the_real_cost():
    ticket = budget.reserve(2.0)
    budget.settle(ticket, 0.5)
    assert ledger_total() == pytest.approx(0.5)


def test_free_providers_never_touch_the_ledger(monkeypatch):
    model.set_fake_responses("hi")
    assert ask("fake:m", "p", effort="high", max_tokens=5) == "hi"
    assert not budget.LEDGER.exists()


def test_real_sdk_error_classes_are_mapped(env, monkeypatch):
    sdk = pytest.importorskip("anthropic", exc_type=ImportError)
    request = httpx.Request("POST", "https://example.invalid")

    def timeout_client(**kw):
        def stream(**req):
            raise sdk.APITimeoutError(request=request)

        return SimpleNamespace(messages=SimpleNamespace(stream=stream))

    monkeypatch.setattr(sdk, "Anthropic", timeout_client)
    with pytest.raises(ModelError, match="APITimeoutError"):
        ask("anthropic:claude-opus-5-5", "p", max_tokens=100)

    def status_client(**kw):
        def stream(**req):
            raise sdk.RateLimitError("slow down", response=httpx.Response(429, request=request), body=None)

        return SimpleNamespace(messages=SimpleNamespace(stream=stream))

    monkeypatch.setattr(sdk, "Anthropic", status_client)
    with pytest.raises(ModelError, match="429"):
        ask("anthropic:claude-opus-5-5", "p", max_tokens=100)
