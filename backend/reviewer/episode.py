import hashlib
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel, ValidationError

from reviewer.frames import duration_s
from reviewer.shots import Shot, detect_shots
from reviewer.transcript import Line, has_audio, transcribe

# bump when shot detection or transcription behaviour changes, so stale caches are ignored
PREPROCESS_VERSION = 2
FRAME_INSET_S = 0.1


class Episode(BaseModel):
    duration: float
    has_audio: bool
    shots: list[Shot]
    lines: list[Line]

    def shot_at(self, t: float) -> Shot:
        if not self.shots:
            raise ValueError("episode has no shots")
        for shot in self.shots:
            if t < shot.end:
                return shot
        return self.shots[-1]

    def lines_in(self, shot: Shot) -> list[Line]:
        return [l for l in self.lines if l.end > shot.start and l.start < shot.end]

    def dialogue(self, shot: Shot) -> str:
        # whole sentences, because models read a cut-off fragment as broken dialogue
        parts = []
        for l in self.lines:
            heard = [shot.start <= (w.start + w.end) / 2 < shot.end for w in l.words]
            if not any(heard):
                continue
            words = [w.text for w in l.words]
            if not all(heard):
                first = heard.index(True)
                last = len(heard) - 1 - heard[::-1].index(True)
                words[first] = "[" + words[first]
                words[last] += "]"
            parts.append(" ".join(words))
        return " / ".join(parts)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(video_path: Path, cache_dir: Path = Path("cache/episodes")) -> Episode:
    video_path = Path(video_path)
    cache_file = Path(cache_dir) / f"{file_sha256(video_path)}-v{PREPROCESS_VERSION}.json"
    if cache_file.exists():
        try:
            return Episode.model_validate_json(cache_file.read_text())
        except (ValidationError, ValueError, OSError):
            pass
    episode = Episode(
        duration=duration_s(video_path),
        has_audio=has_audio(video_path),
        shots=detect_shots(video_path),
        lines=transcribe(video_path),
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".tmp")
    tmp.write_text(episode.model_dump_json())
    tmp.replace(cache_file)
    return episode


def shot_frames(
    video_path: Path, shot: Shot, n: int = 3, height: int = 448
) -> list[tuple[float, bytes]]:
    inset = min(FRAME_INSET_S, shot.duration / 4)
    first, last = shot.start + inset, shot.end - inset
    if n == 1:
        times = [(shot.start + shot.end) / 2]
    else:
        times = [first + (last - first) * i / (n - 1) for i in range(n)]
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(times):
            out = Path(tmp) / f"{i:02d}.jpg"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video_path),
                    "-frames:v", "1", "-vf", f"scale=-2:{height}", "-q:v", "3", "-y", str(out),
                ],
                capture_output=True, check=True,
            )
            if out.exists():
                frames.append((t, out.read_bytes()))
    return frames
