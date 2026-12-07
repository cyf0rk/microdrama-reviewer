import base64
import io
import logging
import math
import os
import time
from collections.abc import Callable
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

log = logging.getLogger(__name__)

DEFAULT_MODELS = {"detector": "ollama:qwen3-vl:30b", "judge": "ollama:qwen3:32b", "critic": "ollama:qwen3:32b"}
Role = Literal["detector", "judge", "critic"]


class ModelError(RuntimeError):
    pass


class PaidModelError(ModelError):
    """A paid call that finished but gave no usable answer, so its cost still has to be recorded"""

    def __init__(self, message: str, tokens_in: int, tokens_out: int, cost_usd: float) -> None:
        super().__init__(message)
        self.tokens_in, self.tokens_out, self.cost_usd = tokens_in, tokens_out, cost_usd


class UsageLog:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, spec: str, task: str, tokens_in: int, tokens_out: int, seconds: float, cost_usd: float = 0.0) -> None:
        self.records.append(
            {
                "spec": spec,
                "task": task,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "seconds": seconds,
                "cost_usd": cost_usd,
            }
        )

    def reset(self) -> None:
        self.records.clear()

    def totals(self) -> dict:
        return {
            "calls": len(self.records),
            "tokens_in": sum(r["tokens_in"] for r in self.records),
            "tokens_out": sum(r["tokens_out"] for r in self.records),
            "seconds": sum(r["seconds"] for r in self.records),
            "cost_usd": sum(r["cost_usd"] for r in self.records),
        }


USAGE = UsageLog()

# text, tokens in, tokens out, and optionally the cost in USD
Reply = tuple

Provider = Callable[..., Reply]


def parse_spec(spec: str) -> tuple[str, str]:
    provider, sep, model = spec.partition(":")
    if not sep or not provider or not model:
        raise ModelError(f"bad model spec {spec!r}, expected '<provider>:<model>'")
    return provider, model


def model_for(role: Role) -> str:
    return os.environ.get(f"{role.upper()}_MODEL") or DEFAULT_MODELS[role]


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout)


def _post(url: str, payload: dict, timeout: float, headers: dict | None = None) -> dict:
    try:
        with _client(timeout) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as e:
        raise ModelError(
            f"{url} returned {e.response.status_code}: {e.response.text[:500]}"
        ) from e
    except (httpx.HTTPError, OSError) as e:
        raise ModelError(f"request to {url} failed: {e!r}") from e


def _b64(images: list[bytes]) -> list[str]:
    return [base64.b64encode(i).decode() for i in images]


def ollama_payload(
    model: str, prompt: str, system: str | None, images: list[bytes],
    schema: type[BaseModel] | None, temperature: float,
) -> dict:
    user: dict[str, Any] = {"role": "user", "content": prompt}
    if images:
        user["images"] = _b64(images)
    messages = ([{"role": "system", "content": system}] if system else []) + [user]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "10m"),
        "options": {
            "temperature": temperature,
            "num_ctx": int(os.environ.get("OLLAMA_NUM_CTX", "32768")),
            # without a cap a rambling reply runs until the context is full
            "num_predict": int(os.environ.get("OLLAMA_NUM_PREDICT", "4096")),
        },
    }
    think = os.environ.get("OLLAMA_THINK", "false").lower()
    # thinking models (qwen3) otherwise reason by default, which is slow and eats tokens
    payload["think"] = {"true": True, "false": False}.get(think, think)
    if schema is not None:
        payload["format"] = schema.model_json_schema()
    return payload


def ollama(model, prompt, system, images, schema, temperature, timeout) -> Reply:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if "://" not in host:
        host = f"http://{host}"
    data = _post(f"{host}/api/chat", ollama_payload(model, prompt, system, images, schema, temperature), timeout)
    text = (data.get("message") or {}).get("content", "")
    return text, data.get("prompt_eval_count", 0), data.get("eval_count", 0)


def openai_payload(
    model: str, prompt: str, system: str | None, images: list[bytes],
    schema: type[BaseModel] | None, temperature: float,
) -> dict:
    content: str | list[dict] = prompt
    if images:
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
            for b in _b64(images)
        ]
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": content}
    ]
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
        }
    return payload


def openai(model, prompt, system, images, schema, temperature, timeout) -> Reply:
    base = os.environ.get("OPENAI_BASE_URL", "http://localhost:1234/v1").rstrip("/")
    key = os.environ.get("OPENAI_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    data = _post(
        f"{base}/chat/completions",
        openai_payload(model, prompt, system, images, schema, temperature),
        timeout,
        headers,
    )
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as e:
        raise ModelError(f"unexpected response shape from {base}") from e
    usage = data.get("usage") or {}
    return text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


# USD per million tokens: input, output, cache read, cache write (5 minute)
# source: claude-api skill model table (cached 2026-11-03), cache write is 1.25x input
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-opus-5": (5.0, 25.0, 0.50, 6.25),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5),
    "claude-sonnet-5": (2.0, 10.0, 0.20, 2.5),
}
DEFAULT_MAX_TOKENS = 16000
# upper bounds used only to reserve budget before a call, so they must err high
IMAGE_TOKENS_FALLBACK = 6000
CHARS_PER_TOKEN_WORST = 2.0
REQUEST_OVERHEAD_TOKENS = 2000
# options that only some providers understand, other providers never receive them
OPTION_PROVIDERS = {"anthropic"}
_SCHEMA_UNSUPPORTED = {"title", "default", "maxItems", "minItems", "minLength", "maxLength", "minimum", "maximum"}


def _sdk():
    # imported late so the other providers work without the package
    try:
        import anthropic as sdk
    except ImportError as e:
        raise ModelError("the anthropic package is not installed") from e
    return sdk


def _strict_schema(node):
    # structured outputs reject some constraints that pydantic emits, the caller validates those instead
    if isinstance(node, list):
        return [_strict_schema(n) for n in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key in _SCHEMA_UNSUPPORTED:
            continue
        if key in ("properties", "$defs"):
            out[key] = {name: _strict_schema(sub) for name, sub in value.items()}
        else:
            out[key] = _strict_schema(value)
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


def _image_tokens(jpeg: bytes) -> int:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            width, height = im.size
    except Exception:
        return IMAGE_TOKENS_FALLBACK
    return math.ceil(width * height / 750)


def _worst_case_usd(prices, prompt: str, system: str | None, images: list[bytes], max_tokens: int) -> float:
    chars = len(prompt) + len(system or "")
    tokens_in = math.ceil(chars / CHARS_PER_TOKEN_WORST) + sum(_image_tokens(i) for i in images) + REQUEST_OVERHEAD_TOKENS
    return (tokens_in * max(prices[0], prices[3]) + max_tokens * prices[1]) / 1e6


def _actual_usd(prices, usage) -> float:
    plain = usage.input_tokens or 0
    read = getattr(usage, "cache_read_input_tokens", None) or 0
    wrote = getattr(usage, "cache_creation_input_tokens", None) or 0
    return (plain * prices[0] + (usage.output_tokens or 0) * prices[1] + read * prices[2] + wrote * prices[3]) / 1e6


def anthropic_provider(
    model, prompt, system, images, schema, temperature, timeout, effort=None, max_tokens=None
) -> Reply:
    # no temperature: current Claude models reject sampling parameters
    from reviewer import budget  # budget imports ModelError from here

    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise ModelError("ANTHROPIC_API_KEY is not set, it is required for anthropic models")
    prices = PRICES.get(model)
    if prices is None:
        raise ModelError(f"no price known for anthropic model {model!r}, choose from {sorted(PRICES)}")
    max_tokens = max_tokens or DEFAULT_MAX_TOKENS

    content: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}} for b in _b64(images)
    ]
    content.append({"type": "text", "text": prompt})
    request: dict[str, Any] = {
        "model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}],
    }
    if system:
        request["system"] = system
    output_config: dict[str, Any] = {}
    if effort:
        output_config["effort"] = effort
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": _strict_schema(schema.model_json_schema())}
    if output_config:
        request["output_config"] = output_config

    sdk = _sdk()
    try:
        # retries off, so every attempt is one reservation
        client = sdk.Anthropic(api_key=key, max_retries=0, timeout=timeout)
    except sdk.AnthropicError as e:
        raise ModelError(f"could not create the anthropic client: {type(e).__name__}") from e

    ticket = budget.reserve(_worst_case_usd(prices, prompt, system, images, max_tokens))
    try:
        # streaming, because a large max_tokens is refused without it
        with client.messages.stream(**request) as stream:
            message = stream.get_final_message()
    except sdk.APIStatusError as e:
        if 400 <= e.status_code < 500 and e.status_code != 408:
            budget.settle(ticket, 0.0)  # rejected before any generation
        raise ModelError(f"anthropic returned {e.status_code} ({getattr(e, 'type', None) or type(e).__name__})") from e
    except sdk.AnthropicError as e:
        # timeouts and dropped connections may still have been billed, so the reservation stays
        raise ModelError(f"anthropic request failed: {type(e).__name__}") from e

    cost = _actual_usd(prices, message.usage)
    try:
        budget.settle(ticket, cost)
    except ModelError:
        log.warning("could not settle the spend ledger, the reservation stays")
    usage = message.usage
    tokens_in = (usage.input_tokens or 0) + (getattr(usage, "cache_read_input_tokens", None) or 0) + (
        getattr(usage, "cache_creation_input_tokens", None) or 0
    )
    tokens_out = usage.output_tokens or 0
    reason = message.stop_reason
    if reason == "refusal":
        raise PaidModelError(f"{model} declined to answer", tokens_in, tokens_out, cost)
    if reason == "max_tokens":
        raise PaidModelError(f"{model} reply was cut off at {max_tokens} tokens", tokens_in, tokens_out, cost)
    text = "".join(b.text for b in message.content if b.type == "text")
    if reason != "end_turn" or not text:
        raise PaidModelError(f"{model} gave no usable reply (stop reason {reason})", tokens_in, tokens_out, cost)
    return text, tokens_in, tokens_out, cost


FAKE_QUEUE: list[str | Callable[[str], str]] = []
FAKE_CALLS: list[dict] = []


def set_fake_responses(*responses: str | Callable[[str], str]) -> None:
    FAKE_QUEUE.clear()
    FAKE_CALLS.clear()
    FAKE_QUEUE.extend(responses)


def fake(model, prompt, system, images, schema, temperature, timeout) -> Reply:
    FAKE_CALLS.append(
        {"model": model, "prompt": prompt, "system": system, "images": images, "schema": schema}
    )
    if not FAKE_QUEUE:
        raise ModelError("fake provider has no queued response")
    reply = FAKE_QUEUE.pop(0)
    text = reply(prompt) if callable(reply) else reply
    return text, len(prompt), len(text)


PROVIDERS: dict[str, Provider] = {"ollama": ollama, "openai": openai, "fake": fake, "anthropic": anthropic_provider}


def ask(
    spec: str,
    prompt: str,
    *,
    system: str | None = None,
    images: list[bytes] | None = None,
    schema: type[BaseModel] | None = None,
    temperature: float = 0.0,
    timeout: float = 600,
    task: str = "",
    effort: str | None = None,
    max_tokens: int | None = None,
) -> BaseModel | str:
    provider_name, model = parse_spec(spec)
    provider = PROVIDERS.get(provider_name)
    if provider is None:
        raise ModelError(f"unknown provider {provider_name!r}, choose from {sorted(PROVIDERS)}")

    def call(text_prompt: str) -> str:
        started = time.monotonic()
        options = {}
        if provider_name in OPTION_PROVIDERS:
            options = {k: v for k, v in (("effort", effort), ("max_tokens", max_tokens)) if v is not None}
        try:
            text, tokens_in, tokens_out, *rest = provider(
                model, text_prompt, system, images or [], schema, temperature, timeout, **options
            )
        except PaidModelError as e:
            USAGE.add(spec, task, e.tokens_in, e.tokens_out, time.monotonic() - started, e.cost_usd)
            raise
        USAGE.add(spec, task, tokens_in, tokens_out, time.monotonic() - started, rest[0] if rest else 0.0)
        return text

    text = call(prompt)
    if schema is None:
        return text
    try:
        return schema.model_validate_json(text)
    except ValidationError as first:
        retry = (
            f"{prompt}\n\nYour previous reply was not valid for the required JSON schema:\n{first}\n"
            "Reply again with only valid JSON."
        )
        try:
            return schema.model_validate_json(call(retry))
        except ValidationError as second:
            raise ModelError(f"{spec} returned invalid JSON twice: {second}") from second
