import base64
import os
import time
from collections.abc import Callable
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

DEFAULT_MODELS = {"detector": "ollama:qwen3-vl:30b", "judge": "ollama:qwen3:32b", "critic": "ollama:qwen3:32b"}
Role = Literal["detector", "judge", "critic"]


class ModelError(RuntimeError):
    pass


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

Reply = tuple[str, int, int]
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


PROVIDERS: dict[str, Provider] = {"ollama": ollama, "openai": openai, "fake": fake}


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
) -> BaseModel | str:
    provider_name, model = parse_spec(spec)
    provider = PROVIDERS.get(provider_name)
    if provider is None:
        raise ModelError(f"unknown provider {provider_name!r}, choose from {sorted(PROVIDERS)}")

    def call(text_prompt: str) -> str:
        started = time.monotonic()
        text, tokens_in, tokens_out = provider(
            model, text_prompt, system, images or [], schema, temperature, timeout
        )
        USAGE.add(spec, task, tokens_in, tokens_out, time.monotonic() - started)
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
