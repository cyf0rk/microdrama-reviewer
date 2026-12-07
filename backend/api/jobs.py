import json
import logging
import os
import queue
import threading
from pathlib import Path

from api import config, engine
from reviewer.budget import BudgetExceeded

log = logging.getLogger("api.jobs")


def job_file(job_id: str) -> Path:
    return config.UPLOAD_DIR / f"{job_id}.json"


def write_job(job_id: str, job: dict) -> None:
    path = job_file(job_id)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(job))
    os.replace(tmp, path)


def read_job(job_id: str) -> dict | None:
    try:
        return json.loads(job_file(job_id).read_text())
    except (OSError, ValueError):
        return None


def new_job(job_id: str, video_name: str, duration: float) -> None:
    write_job(
        job_id,
        {"id": job_id, "status": "queued", "duration": duration, "issues": [], "error": None, "video": video_name},
    )


def recover() -> None:
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for path in config.UPLOAD_DIR.glob("*.json"):
        job = read_job(path.stem)
        if job and job.get("status") in ("queued", "running"):
            write_job(path.stem, {**job, "status": "failed", "error": config.RESTART_MESSAGE})


def _process(job_id: str) -> None:
    job = read_job(job_id)
    if job is None:
        return
    write_job(job_id, {**job, "status": "running"})
    try:
        found = engine.run_review(config.UPLOAD_DIR / job["video"])
        issues = [
            {"timecode": i.timecode, "time": i.time, "category": i.category, "description": i.description, "severity": i.severity}
            for i in found
        ]
        write_job(job_id, {**job, "status": "done", "issues": issues})
    except BudgetExceeded:
        log.warning("review %s refused, spending cap reached", job_id)
        write_job(job_id, {**job, "status": "failed", "error": config.LIMIT_MESSAGE})
    except Exception:
        log.exception("review %s failed", job_id)
        write_job(job_id, {**job, "status": "failed", "error": config.FAILED_MESSAGE})


class Worker:
    def __init__(self) -> None:
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="review-worker", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, job_id: str) -> None:
        self._queue.put(job_id)

    def stop(self) -> None:
        self._queue.put(None)

    def _loop(self) -> None:
        while (job_id := self._queue.get()) is not None:
            try:
                _process(job_id)
            except Exception:
                log.exception("worker failed on %s", job_id)
