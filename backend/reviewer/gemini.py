import base64
import json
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

# streamed, because a connection that stays silent for about a minute while the model thinks gets dropped
URL = "https://generativelanguage.googleapis.com/v1beta/models/{name}:streamGenerateContent?alt=sse"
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
# gemini-3.1-pro-preview is priced above the list price on purpose so the spending cap errs on the safe side
PRICES_UNTIL_2026_END = {"gemini-3.8-flash": (0.75, 3.75), "gemini-3.1-pro-preview": (2.50, 15.0)}
PRICES_FROM_2027 = {"gemini-3.8-flash": (1.50, 7.50), "gemini-3.1-pro-preview": (2.50, 15.0)}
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


def _text_of(candidate: dict) -> str:
    parts = (candidate.get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _join(body: str) -> tuple[str, str | None, dict]:
    """Text, finish reason and token counts from all the streamed chunks"""
    text, reason, usage = "", None, {}
    for line in body.splitlines():
        if not line.startswith("data:"):
            continue
        chunk = json.loads(line[5:])
        # a blocked prompt comes back with no candidates
        candidate = (chunk.get("candidates") or [{}])[0]
        text += _text_of(candidate)
        reason = candidate.get("finishReason") or (chunk.get("promptFeedback") or {}).get("blockReason") or reason
        # each chunk carries the running totals
        usage |= chunk.get("usageMetadata") or {}
    return text, reason, usage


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
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": "video/mp4", "data": data}, "videoMetadata": {"fps": fps}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "maxOutputTokens": max_tokens,
            "mediaResolution": "MEDIA_RESOLUTION_HIGH",
            # thought summaries keep the stream from going silent
            "thinkingConfig": {"thinkingLevel": THINKING_LEVEL, "includeThoughts": True},
            "responseMimeType": "application/json",
            "responseJsonSchema": _strict_schema(schema.model_json_schema()),
        },
    }
    headers = {"x-goog-api-key": key}

    ticket = budget.reserve(worst_case_usd(price, prompt, system, duration_s, fps, max_tokens), budget.GEMINI_POOL)
    try:
        with model._client(timeout) as client:
            with client.stream("POST", URL.format(name=name), json=body, headers=headers) as resp:
                resp.read()
    except (httpx.HTTPError, OSError) as e:
        # timeouts and dropped connections may still have been billed, so the reservation stays
        raise ModelError(f"gemini request failed: {type(e).__name__}") from e
    if resp.status_code >= 400:
        # an overloaded 503 is turned away before any generation, like most 4xx
        if resp.status_code == 503 or (resp.status_code < 500 and resp.status_code != 408):
            budget.settle(ticket, 0.0, budget.GEMINI_POOL)
        try:
            error = resp.json()["error"]
            reason = error.get("status") or error["code"]
        except (ValueError, KeyError, TypeError, AttributeError):
            reason = "no detail"
        raise ModelError(f"gemini returned {resp.status_code} ({str(reason)[:60]})")
    try:
        text, reason, usage = _join(resp.content.decode("utf-8"))
        tokens_in = int(usage["promptTokenCount"])
        tokens_out = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
    except (ValueError, KeyError, TypeError) as e:
        # no usable usage numbers, so the cost is unknown and the reservation stays
        raise ModelError("gemini reply had no usable usage, the reservation stays") from e

    cost = (tokens_in * price[0] + tokens_out * price[1]) / 1e6
    try:
        budget.settle(ticket, cost, budget.GEMINI_POOL)
    except ModelError:
        log.warning("could not settle the gemini spend ledger, the reservation stays")

    if reason == "MAX_TOKENS":
        raise PaidModelError(f"{name} reply was cut off at {max_tokens} tokens", tokens_in, tokens_out, cost)
    if reason != "STOP":
        raise PaidModelError(f"{name} did not complete, it may have been blocked ({reason})", tokens_in, tokens_out, cost)
    if not text:
        raise PaidModelError(f"{name} gave an empty reply", tokens_in, tokens_out, cost)
    return text, tokens_in, tokens_out, cost
