"""Test-only launcher: the real FastAPI app with the review engine replaced by a scripted fake.

Per-review behaviour comes from files in E2E_DIR/control, keyed by the title tag of the uploaded
clip, so tests running in any order never share a scenario. Nothing here can reach a model.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

# first, so nothing imported later can see a key
for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
    os.environ[name] = ""

E2E_DIR = Path(os.environ["E2E_DIR"])
PORT = int(os.environ["E2E_API_PORT"])
CONTROL = E2E_DIR / "control"
SEEN = E2E_DIR / "seen"
HOLD_TIMEOUT_S = 90

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

# reviewer.model calls load_dotenv() on import, which would read the repo .env, so give it a no-op
dotenv = types.ModuleType("dotenv")
dotenv.load_dotenv = lambda *a, **k: False
sys.modules["dotenv"] = dotenv

from reviewer.budget import BudgetExceeded  # noqa: E402
from reviewer.schema import Issue  # noqa: E402


def _scenario_id(path: Path) -> str:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format_tags=title", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, timeout=30, check=True,
    )
    sid = out.stdout.strip()
    if not re.fullmatch(r"[a-z0-9-]{1,64}", sid):
        raise RuntimeError(f"clip has no scenario title: {sid!r}")
    return sid


def run_review(path: Path) -> list[Issue]:
    sid = _scenario_id(path)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    SEEN.mkdir(parents=True, exist_ok=True)
    (SEEN / f"{sid}.json").write_text(json.dumps({"size": path.stat().st_size, "sha256": digest.hexdigest()}))

    spec = json.loads((CONTROL / f"{sid}.json").read_text())
    if spec.get("hold"):
        release = CONTROL / f"{sid}.release"
        deadline = time.monotonic() + HOLD_TIMEOUT_S
        while not release.exists():
            if time.monotonic() > deadline:
                raise RuntimeError("held review was never released")
            time.sleep(0.05)
    if spec.get("mode") == "budget":
        raise BudgetExceeded("cap hit, secret-internal-detail /srv/ledger.json")
    if spec.get("mode") == "fail":
        raise RuntimeError("secret-internal-detail Traceback /srv/app.py sk-ant-fake")
    return [Issue(**issue) for issue in spec.get("issues", [])]


# replaces api.engine before api.jobs imports it, so the real engine and its model clients never load
engine = types.ModuleType("api.engine")
engine.run_review = run_review
sys.modules["api.engine"] = engine

from api import config  # noqa: E402

config.UPLOAD_DIR = E2E_DIR / "uploads"
config.MAX_BYTES = int(os.environ.get("E2E_MAX_BYTES", config.MAX_BYTES))

import uvicorn  # noqa: E402
from api.main import app  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
