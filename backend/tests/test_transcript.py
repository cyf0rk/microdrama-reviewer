import subprocess
from pathlib import Path

import pytest

from reviewer import transcript
from reviewer.transcript import Word, split_lines, transcribe


def words(*specs: tuple[float, float, str]) -> list[Word]:
    return [Word(start=s, end=e, text=t, probability=0.9) for s, e, t in specs]


def test_split_at_sentence_end():
    lines = split_lines(words((0.0, 0.3, "Hello"), (0.3, 0.6, "there."), (0.7, 1.0, "How"), (1.0, 1.3, "are"), (1.3, 1.6, "you?")))
    assert [l.text for l in lines] == ["Hello there.", "How are you?"]
    assert lines[0].start == 0.0 and lines[0].end == 0.6
    assert len(lines[1].words) == 3


def test_split_at_long_pause():
    lines = split_lines(words((0.0, 0.3, "and"), (0.3, 0.6, "then"), (1.5, 1.8, "nothing"), (1.8, 2.1, "happened")))
    assert [l.text for l in lines] == ["and then", "nothing happened"]


def test_short_pause_keeps_line():
    lines = split_lines(words((0.0, 0.3, "so"), (0.8, 1.1, "yes")))
    assert len(lines) == 1


def test_pause_exactly_at_limit_keeps_line():
    lines = split_lines(words((0.0, 0.4, "so"), (1.0, 1.3, "yes")))
    assert len(lines) == 1


def test_trailing_words_without_punctuation():
    lines = split_lines(words((0.0, 0.3, "Done."), (0.4, 0.7, "and"), (0.7, 1.0, "more")))
    assert [l.text for l in lines] == ["Done.", "and more"]


def test_no_words():
    assert split_lines([]) == []


def test_no_audio_returns_empty_without_model(tmp_path, monkeypatch):
    video = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=10:d=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True, capture_output=True,
    )
    monkeypatch.setenv("WHISPER_MODEL", str(tmp_path / "missing"))
    assert transcribe(video) == []


def test_missing_model_dir_raises(tmp_path, monkeypatch):
    video = tmp_path / "tone.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=10:d=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video),
        ],
        check=True, capture_output=True,
    )
    monkeypatch.setenv("WHISPER_MODEL", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="WHISPER_MODEL"):
        transcribe(video)


def test_model_dir_env_override(monkeypatch):
    monkeypatch.setenv("WHISPER_MODEL", "/somewhere/else")
    assert transcript.model_dir() == Path("/somewhere/else")
    monkeypatch.delenv("WHISPER_MODEL")
    assert transcript.model_dir().parts[-2:] == ("cache", "whisper-large-v3")
