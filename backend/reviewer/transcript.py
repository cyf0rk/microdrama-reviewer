import os
import subprocess
from pathlib import Path

import numpy as np
from pydantic import BaseModel

PAUSE_S = 0.6
SENTENCE_END = (".", "?", "!", "…", "。", "？", "！")
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "cache" / "whisper-large-v3"


class Word(BaseModel):
    start: float
    end: float
    text: str
    probability: float


class Line(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word]


def has_audio(video_path: Path) -> bool:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=index", "-of", "csv=p=0", str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    return bool(out.stdout.strip())


def _decode_audio(video_path: Path) -> np.ndarray:
    # decoded with ffmpeg because faster-whisper's own decoder fails against the av build resolved here
    out = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(video_path), "-vn", "-map", "0:a:0",
            "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
        ],
        capture_output=True, check=True,
    )
    return np.frombuffer(out.stdout, dtype=np.float32)


def model_dir() -> Path:
    return Path(os.environ.get("WHISPER_MODEL") or DEFAULT_MODEL_DIR)


def _line(words: list[Word]) -> Line:
    text = " ".join(w.text.strip() for w in words).strip()
    return Line(start=words[0].start, end=words[-1].end, text=text, words=words)


def split_lines(words: list[Word], pause_s: float = PAUSE_S) -> list[Line]:
    lines: list[Line] = []
    current: list[Word] = []
    for word in words:
        if current and word.start - current[-1].end > pause_s:
            lines.append(_line(current))
            current = []
        current.append(word)
        if word.text.strip().endswith(SENTENCE_END):
            lines.append(_line(current))
            current = []
    if current:
        lines.append(_line(current))
    return lines


def transcribe(video_path: Path) -> list[Line]:
    video_path = Path(video_path)
    if not has_audio(video_path):
        return []
    path = model_dir()
    if not path.is_dir():
        raise FileNotFoundError(
            f"whisper model directory not found: {path} (set WHISPER_MODEL or place the model there)"
        )
    from faster_whisper import WhisperModel

    model = WhisperModel(str(path), device="cpu", compute_type="int8", local_files_only=True)
    segments, _ = model.transcribe(
        _decode_audio(video_path), word_timestamps=True, vad_filter=True,
        # carrying text over makes one unpunctuated segment strip punctuation from the rest
        condition_on_previous_text=False,
    )
    words = [
        Word(start=w.start, end=w.end, text=w.word.strip(), probability=w.probability)
        for seg in segments
        for w in (seg.words or [])
        if w.word.strip()
    ]
    return split_lines(words)
