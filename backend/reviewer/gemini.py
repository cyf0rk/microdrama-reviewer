import base64
import logging
import math
import os
from datetime import date
from typing import Any

import httpx
from pydantic import BaseModel

from reviewer import budget, model
from reviewer.model import ModelError, PaidModelError, Reply, _strict_schema

log = logging.getLogger(__name__)

# the Interactions API, the default endpoint in Google's docs, store=false keeps the video out of Google's storage
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
# a request over 20 MB must use the Files API, which stores the video at Google, so it is refused instead
INLINE_LIMIT_BYTES = 20 * 1000 * 1000
FRAME_TOKENS_HIGH = 280
AUDIO_TOKENS_PER_S = 32
# upper bounds used only to reserve budget before a call, so they must err high
MEDIA_MARGIN = 1.1
CHARS_PER_TOKEN_WORST = 2.0
REQUEST_OVERHEAD_TOKENS = 2000
THINKING_LEVEL = "medium"
# USD per million tokens: input, output including thinking
PRICES_UNTIL_2026_END = {"gemini-3.8-flash": (0.75, 3.75)}
PRICES_FROM_2027 = {"gemini-3.8-flash": (1.50, 7.50)}
PRICE_CHANGE = date(2027, 1, 1)


def prices(name: str, today: date | None = None) -> tuple[float, float]:
    table = PRICES_FROM_2027 if (today or date.today()) >= PRICE_CHANGE else PRICES_UNTIL_2026_END
    if name not in table:
        raise ModelError(f"no price known for gemini model {name!r}, choose from {sorted(table)}")
    return table[name]


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ModelError("GEMINI_API_KEY is not set, it is required for gemini models")
    return key


def worst_case_usd(price: tuple[float, float], prompt: str, system: str, duration_s: float, fps: float, max_tokens: int) -> float:
    seconds = math.ceil(duration_s)
    media = math.ceil((math.ceil(seconds * fps) * FRAME_TOKENS_HIGH + seconds * AUDIO_TOKENS_PER_S) * MEDIA_MARGIN)
    text = math.ceil((len(prompt) + len(system)) / CHARS_PER_TOKEN_WORST)
    return ((media + text + REQUEST_OVERHEAD_TOKENS) * price[0] + max_tokens * price[1]) / 1e6


def _text_of(data: dict) -> str:
    parts = []
    for step in data.get("steps") or []:
        if step.get("type") == "model_output":
            parts += [c.get("text", "") for c in step.get("content") or [] if c.get("type") == "text"]
    return "".join(parts)


def generate(
    name: str, prompt: str, system: str, video: bytes, duration_s: float, fps: float,
    schema: type[BaseModel], timeout: float, max_tokens: int,
) -> Reply:
    key = api_key()
    price = prices(name)
    data = base64.b64encode(video).decode()
    if len(data) + len(prompt) + len(system) > INLINE_LIMIT_BYTES:
        raise ModelError(
            f"the video proxy is {len(video) / 1e6:.1f} MB, too big to send inline (limit about 14 MB), "
            "refusing to use the Files API because it stores the video at Google"
        )
    body: dict[str, Any] = {
        "model": name,
        "system_instruction": system,
        "input": [
            {
                "type": "video", "data": data, "mime_type": "video/mp4", "resolution": "high",
                "processing": {"type": "static", "fps": fps},
            },
            {"type": "text", "text": prompt},
        ],
        "generation_config": {"max_output_tokens": max_tokens, "thinking_level": THINKING_LEVEL},
        "response_format": {"type": "text", "mime_type": "application/json", "schema": _strict_schema(schema.model_json_schema())},
        "store": False,
    }
    headers = {"x-goog-api-key": key}
    revision = os.environ.get("GEMINI_API_REVISION", "").strip()
    if revision:
        headers["Api-Revision"] = revision

    ticket = budget.reserve(worst_case_usd(price, prompt, system, duration_s, fps, max_tokens), budget.GEMINI_POOL)
    try:
        with model._client(timeout) as client:
            resp = client.post(URL, json=body, headers=headers)
    except (httpx.HTTPError, OSError) as e:
        # timeouts and dropped connections may still have been billed, so the reservation stays
        raise ModelError(f"gemini request failed: {type(e).__name__}") from e
    if resp.status_code >= 400:
        if resp.status_code < 500 and resp.status_code != 408:
            budget.settle(ticket, 0.0, budget.GEMINI_POOL)  # rejected before any generation
        try:
            reason = resp.json()["error"]["status"]
        except (ValueError, KeyError, TypeError):
            reason = "no detail"
        raise ModelError(f"gemini returned {resp.status_code} ({str(reason)[:60]})")
    try:
        reply = resp.json()
        usage = reply["usage"]
        tokens_in = int(usage["total_input_tokens"])
        tokens_out = int(usage.get("total_output_tokens") or 0) + int(usage.get("total_thought_tokens") or 0)
    except (ValueError, KeyError, TypeError) as e:
        # no usable usage numbers, so the cost is unknown and the reservation stays
        raise ModelError("gemini reply had no usable usage, the reservation stays") from e

    cost = (tokens_in * price[0] + tokens_out * price[1]) / 1e6
    try:
        budget.settle(ticket, cost, budget.GEMINI_POOL)
    except ModelError:
        log.warning("could not settle the gemini spend ledger, the reservation stays")

    status = reply.get("status")
    text = _text_of(reply)
    if status == "incomplete":
        raise PaidModelError(f"{name} reply was cut off at {max_tokens} tokens", tokens_in, tokens_out, cost)
    if status != "completed" or reply.get("errors"):
        raise PaidModelError(f"{name} did not complete, it may have been blocked (status {status})", tokens_in, tokens_out, cost)
    if not text:
        raise PaidModelError(f"{name} gave an empty reply", tokens_in, tokens_out, cost)
    return text, tokens_in, tokens_out, cost
