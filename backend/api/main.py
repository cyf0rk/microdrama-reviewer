import hmac
import json
import logging
import math
import os
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from python_multipart.multipart import MultipartParser, parse_options_header

from api import config, jobs

log = logging.getLogger("api")

MAX_WRONG_CODES = 3
LOCKOUT_S = 60


class CodeGuard:
    # one lock for everyone, because behind the tunnel a client's address can be faked in headers
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.wrong = 0
        self.locked_until = 0.0

    def check(self, given: str, code: str) -> None:
        with self.lock:
            wait = self.locked_until - time.monotonic()
            # checked before the code, so guessing during a lockout teaches nothing
            if wait > 0:
                raise HTTPException(429, f"Too many wrong codes. Try again in {math.ceil(wait)} seconds.")
            if hmac.compare_digest(given.encode(), code.encode()):
                self.wrong = 0
                return
            self.wrong += 1
            if self.wrong >= MAX_WRONG_CODES:
                self.wrong = 0
                self.locked_until = time.monotonic() + LOCKOUT_S
        raise HTTPException(401, "Wrong access code.")


guard = CodeGuard()

BAD_FILE = "That file could not be read as a video. Please upload an mp4, mov, webm or m4v file."


@asynccontextmanager
async def lifespan(app: FastAPI):
    jobs.recover()
    worker = jobs.Worker()
    worker.start()
    app.state.worker = worker
    yield
    worker.stop()


app = FastAPI(title="Episode reviewer", lifespan=lifespan)


class TooLarge(Exception):
    pass


def probe_duration(path: Path) -> float:
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=codec_type:format=duration", "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=30, check=True,
        )
        info = json.loads(out.stdout)
        if not info.get("streams"):
            raise ValueError("no video stream")
        return float(info["format"]["duration"])
    except (subprocess.SubprocessError, OSError, ValueError, KeyError):
        raise HTTPException(422, BAD_FILE) from None


async def save_upload(request: Request, dest_dir: Path, job_id: str) -> Path:
    """Streams the multipart body straight to disk so nothing is spooled elsewhere"""
    _, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary")
    if not boundary:
        raise HTTPException(422, "Send the video as a multipart form with a file field.")

    state: dict = {"name": None, "filename": None, "header": b"", "file": None, "dest": None, "size": 0}

    def on_header_field(data, start, end):
        state["header"] = data[start:end].lower()

    def on_header_value(data, start, end):
        if state["header"] != b"content-disposition":
            return
        _, disp = parse_options_header(data[start:end])
        state["name"] = disp.get(b"name")
        state["filename"] = disp.get(b"filename")

    def on_headers_finished():
        if state["name"] != b"file" or state["filename"] is None:
            return
        name = state["filename"].decode("utf-8", "replace")
        ext = Path(name).suffix.lower()
        if ext not in config.EXTENSIONS:
            raise HTTPException(422, "Unsupported file type. Please upload an mp4, mov, webm or m4v file.")
        state["dest"] = dest_dir / f"{job_id}{ext}"
        state["file"] = open(state["dest"], "wb")

    def on_part_data(data, start, end):
        f = state["file"]
        if f is None:
            return
        state["size"] += end - start
        if state["size"] > config.MAX_BYTES:
            raise TooLarge
        f.write(data[start:end])

    def on_part_end():
        if state["file"] is not None:
            state["file"].close()
            state["file"] = None
        state["name"] = state["filename"] = None

    parser = MultipartParser(
        boundary,
        {
            "on_header_field": on_header_field,
            "on_header_value": on_header_value,
            "on_headers_finished": on_headers_finished,
            "on_part_data": on_part_data,
            "on_part_end": on_part_end,
        },
    )
    try:
        async for chunk in request.stream():
            parser.write(chunk)
        parser.finalize()
    except TooLarge:
        _discard(state)
        limit_mb = config.MAX_BYTES // (1024 * 1024)
        raise HTTPException(413, f"That file is too large. The limit is {limit_mb} MB.") from None
    except HTTPException:
        _discard(state)
        raise
    except Exception:
        _discard(state)
        log.exception("upload failed")
        raise HTTPException(422, "The upload could not be read. Please try again.") from None
    if state["dest"] is None or state["size"] == 0:
        _discard(state)
        raise HTTPException(422, "No file was uploaded.")
    return state["dest"]


def _discard(state: dict) -> None:
    if state["file"] is not None:
        state["file"].close()
    if state["dest"] is not None:
        state["dest"].unlink(missing_ok=True)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/reviews", status_code=202)
async def create_review(request: Request):
    code = os.environ.get("ACCESS_CODE", "")
    if code:
        guard.check(request.headers.get("x-access-code", ""), code)
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > config.MAX_BYTES + 1024 * 1024:
        limit_mb = config.MAX_BYTES // (1024 * 1024)
        raise HTTPException(413, f"That file is too large. The limit is {limit_mb} MB.")
    job_id = str(uuid.uuid4())
    path = await save_upload(request, config.UPLOAD_DIR, job_id)
    try:
        duration = await run_in_threadpool(probe_duration, path)
        if duration > config.MAX_DURATION_S:
            raise HTTPException(422, f"That video is longer than {config.MAX_DURATION_S // 60} minutes.")
    except HTTPException:
        path.unlink(missing_ok=True)
        raise
    jobs.new_job(job_id, path.name, duration)
    request.app.state.worker.submit(job_id)
    return {"id": job_id}


def _load(review_id: UUID) -> dict:
    job = jobs.read_job(str(review_id))
    if job is None:
        raise HTTPException(404, "Review not found.")
    return job


@app.get("/api/reviews/{review_id}")
def get_review(review_id: UUID):
    job = _load(review_id)
    return {k: job[k] for k in ("id", "status", "duration", "issues", "error")}


@app.get("/api/reviews/{review_id}/video")
def get_video(review_id: UUID):
    job = _load(review_id)
    path = config.UPLOAD_DIR / job["video"]
    if not path.is_file():
        raise HTTPException(404, "Review not found.")
    return FileResponse(path, media_type=config.EXTENSIONS[path.suffix])
