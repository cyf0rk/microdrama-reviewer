import io
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx
from PIL import Image

from evals.dataset import load_units
from reviewer.model import ask, model_for, parse_spec

Check = tuple[bool, str, str]


def check_binary(name: str) -> Check:
    path = shutil.which(name)
    return (path is not None, f"{name} on PATH", "" if path else "install ffmpeg, e.g. `brew install ffmpeg`")


def check_data(root: Path = Path("data")) -> Check:
    try:
        units = load_units("dev", root)
    except (OSError, KeyError, ValueError) as e:
        return False, "data/_analysis/split.json and dev units", f"{type(e).__name__}: put the data/ folder in place"
    return True, f"dev units load ({len(units)} units)", ""


def ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    return host if "://" in host else f"http://{host}"


def pulled_models() -> tuple[list[str] | None, str]:
    host = ollama_host()
    try:
        resp = httpx.get(f"{host}/api/tags", timeout=5)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])], host
    except (httpx.HTTPError, ValueError, OSError):
        return None, host


def is_pulled(model: str, names: list[str]) -> bool:
    return model in names or (":" not in model and f"{model}:latest" in names)


def solid_image() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (200, 0, 0)).save(buf, "JPEG")
    return buf.getvalue()


def smoke(spec: str, role: str) -> Check:
    label = f"{role} smoke call ({spec})"
    started = time.monotonic()
    try:
        if role == "detector":
            reply = ask(spec, "What color is this image? Answer in one word.", images=[solid_image()], task="doctor")
        else:
            reply = ask(spec, "Reply with OK", task="doctor")
    except Exception as e:
        return False, label, f"{type(e).__name__}: {str(e)[:150]}"
    return True, f"{label}: {time.monotonic() - started:.1f}s, reply {str(reply).strip()[:40]!r}", ""


def run_checks() -> list[Check]:
    checks = [check_binary("ffmpeg"), check_binary("ffprobe"), check_data()]
    specs = {"detector": model_for("detector"), "judge": model_for("judge")}
    if any(parse_spec(s)[0] == "ollama" for s in specs.values()):
        names, host = pulled_models()
        checks.append(
            (names is not None, f"Ollama reachable at {host}", "start it with `ollama serve` or set OLLAMA_HOST")
            if names is None
            else (True, f"Ollama reachable at {host}", "")
        )
        for spec in specs.values():
            provider, model = parse_spec(spec)
            if provider == "ollama" and names is not None:
                ok = is_pulled(model, names)
                checks.append((ok, f"model pulled: {model}", "" if ok else f"ollama pull {model}"))
    for role, spec in specs.items():
        checks.append(smoke(spec, role))
    return checks


def main() -> None:
    results = run_checks()
    for ok, label, hint in results:
        print(f"{'✓' if ok else '✗'} {label}" + (f"\n    fix: {hint}" if not ok and hint else ""))
    sys.exit(0 if all(ok for ok, _, _ in results) else 1)
