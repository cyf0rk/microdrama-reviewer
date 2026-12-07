import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from scenedetect import AdaptiveDetector, ContentDetector, FrameTimecode
from scenedetect.detector import SceneDetector

from reviewer.frames import duration_s

MIN_SHOT_S = 0.3
BLACK_BELOW = 12.0
SCAN_SIZE = 128
THUMB = 64
SAME_STRUCTURE = 0.9
DETECTOR = "content"
MOTION_FPS = 10.0


class Shot(BaseModel):
    index: int
    start: float
    end: float
    motion: float
    brightness: float
    is_black: bool

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class _Scan:
    fps: float
    frame_count: int = 0
    cuts: dict[str, list[int]] = field(default_factory=dict)
    # (time, mean gray) per motion sample
    samples: list[tuple[float, float]] = field(default_factory=list)
    # (time of the later frame, time of the earlier frame, mean abs gray diff)
    diffs: list[tuple[float, float, float]] = field(default_factory=list)
    # cut frames whose neighbours share structure, i.e. a lighting flash rather than a new shot
    flashes: set[int] = field(default_factory=set)


def _thumb(gray: np.ndarray) -> np.ndarray:
    k = SCAN_SIZE // THUMB
    small = gray.reshape(THUMB, k, THUMB, k).mean(axis=(1, 3)).ravel()
    small = small - small.mean()
    norm = np.linalg.norm(small)
    return small / norm if norm > 1e-3 else np.zeros_like(small)


def _is_flash(recent: dict[int, np.ndarray], frame: int) -> bool:
    # a merged cut can be reported a frame or two before the real change, so look a few frames past it
    before = recent.get(frame - 1)
    after = [recent[k] for k in (frame, frame + 1, frame + 2) if k in recent]
    return before is not None and bool(after) and all(float(before @ a) >= SAME_STRUCTURE for a in after)


def make_detector(name: str, fps: float) -> SceneDetector:
    min_len = max(1, round(MIN_SHOT_S * fps))
    if name == "adaptive":
        return AdaptiveDetector(min_scene_len=min_len)
    if name == "content":
        # 27 (the default) fires on motion blur and light pulses in these videos, 35 did not in a visual check
        return ContentDetector(threshold=35.0, min_scene_len=min_len)
    raise ValueError(f"unknown detector {name!r}")


def _fps(video_path: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    num, _, den = out.stdout.strip().partition("/")
    fps = float(num) / float(den or 1)
    return fps if fps > 0 else 30.0


def scan(video_path: Path, detectors: dict[str, SceneDetector] | None = None) -> _Scan:
    """One ffmpeg pass at low resolution feeding the scene detectors and the motion/brightness sampler"""
    video_path = Path(video_path)
    fps = _fps(video_path)
    detectors = detectors if detectors is not None else {DETECTOR: make_detector(DETECTOR, fps)}
    result = _Scan(fps=fps, cuts={name: [] for name in detectors})
    step = max(1, round(fps / MOTION_FPS))
    size = SCAN_SIZE * SCAN_SIZE * 3
    proc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-i", str(video_path), "-an", "-map", "0:v:0",
            "-vf", f"scale={SCAN_SIZE}:{SCAN_SIZE}:flags=area", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    recent: dict[int, np.ndarray] = {}
    pending: list[int] = []
    prev_gray: np.ndarray | None = None
    prev_t = 0.0
    n = 0
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(SCAN_SIZE, SCAN_SIZE, 3)
        tc = FrameTimecode(n, fps)
        gray = frame.mean(axis=2, dtype=np.float32)
        recent[n] = _thumb(gray)
        recent.pop(n - 40, None)
        for name, det in detectors.items():
            found = [c.frame_num for c in det.process_frame(tc, frame)]
            result.cuts[name].extend(found)
            pending.extend(found)
        for f in [f for f in pending if f + 2 <= n]:
            pending.remove(f)
            if _is_flash(recent, f):
                result.flashes.add(f)
        if n % step == 0:
            t = n / fps
            result.samples.append((t, float(gray.mean())))
            if prev_gray is not None:
                result.diffs.append((t, prev_t, float(np.abs(gray - prev_gray).mean())))
            prev_gray, prev_t = gray, t
        n += 1
    proc.stdout.close()
    proc.wait()
    result.frame_count = n
    if n:
        last = FrameTimecode(n, fps)
        for name, det in detectors.items():
            result.cuts[name].extend(c.frame_num for c in det.post_process(last))
        result.flashes.update(f for f in pending if _is_flash(recent, f))
    return result


def build_shots(scanned: _Scan, cut_frames: list[int], duration: float) -> list[Shot]:
    fps = scanned.fps
    cuts = sorted({f / fps for f in cut_frames if MIN_SHOT_S <= f / fps <= duration - MIN_SHOT_S})
    bounds = [0.0]
    for c in cuts:
        if c - bounds[-1] >= MIN_SHOT_S and duration - c >= MIN_SHOT_S:
            bounds.append(c)
    bounds.append(duration)
    shots = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        lum = [b for t, b in scanned.samples if start <= t < end]
        if not lum and scanned.samples:
            mid = (start + end) / 2
            lum = [min(scanned.samples, key=lambda s: abs(s[0] - mid))[1]]
        # pairs straddling a cut belong to no shot, so the cut itself never counts as motion
        diffs = [d for t, tp, d in scanned.diffs if start <= tp and t < end]
        brightness = float(np.mean(lum)) if lum else 0.0
        shots.append(
            Shot(
                index=i,
                start=round(start, 3),
                end=round(end, 3),
                motion=float(np.mean(diffs)) if diffs else 0.0,
                brightness=brightness,
                is_black=brightness < BLACK_BELOW,
            )
        )
    return shots


def detect_shots(video_path: Path, detector: str = DETECTOR) -> list[Shot]:
    video_path = Path(video_path)
    duration = duration_s(video_path)
    scanned = scan(video_path, {detector: make_detector(detector, _fps(video_path))})
    cuts = [f for f in scanned.cuts[detector] if f not in scanned.flashes]
    return build_shots(scanned, cuts, duration)
