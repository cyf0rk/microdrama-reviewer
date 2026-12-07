import io
import subprocess

import pytest
from PIL import Image

from reviewer import episode as episode_mod
from reviewer.episode import Episode, prepare, shot_frames
from reviewer.shots import Shot
from reviewer.transcript import Line, Word


def make_video(path, with_audio: bool):
    args = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=320x240:r=30:d=1.5",
        "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=30:d=1.5",
    ]
    if with_audio:
        args += ["-f", "lavfi", "-i", "sine=frequency=440:duration=3"]
    args += ["-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]"]
    if with_audio:
        args += ["-map", "2:a", "-c:a", "aac"]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(args, check=True, capture_output=True)
    return path


def shot(i, start, end):
    return Shot(index=i, start=start, end=end, motion=0.0, brightness=100.0, is_black=False)


def line(start, end):
    return Line(start=start, end=end, text="x", words=[Word(start=start, end=end, text="x", probability=0.9)])


def test_shot_at_and_lines_in():
    ep = Episode(
        duration=6.0, has_audio=True,
        shots=[shot(0, 0.0, 2.0), shot(1, 2.0, 4.0), shot(2, 4.0, 6.0)],
        lines=[line(0.5, 1.5), line(1.8, 2.4), line(4.0, 5.0)],
    )
    assert ep.shot_at(0.0).index == 0
    assert ep.shot_at(1.99).index == 0
    assert ep.shot_at(2.0).index == 1
    assert ep.shot_at(99.0).index == 2
    assert [l.start for l in ep.lines_in(ep.shots[0])] == [0.5, 1.8]
    assert [l.start for l in ep.lines_in(ep.shots[1])] == [1.8]
    assert [l.start for l in ep.lines_in(ep.shots[2])] == [4.0]


def test_prepare_caches_by_content(tmp_path, monkeypatch):
    video = make_video(tmp_path / "a.mp4", with_audio=True)
    cache = tmp_path / "cache"
    calls = {"shots": 0, "transcribe": 0}

    def fake_shots(path):
        calls["shots"] += 1
        return [shot(0, 0.0, 1.5), shot(1, 1.5, 3.0)]

    def fake_transcribe(path):
        calls["transcribe"] += 1
        return [line(0.2, 1.0)]

    monkeypatch.setattr(episode_mod, "detect_shots", fake_shots)
    monkeypatch.setattr(episode_mod, "transcribe", fake_transcribe)

    first = prepare(video, cache)
    assert first.has_audio and len(first.shots) == 2 and len(first.lines) == 1
    assert first.duration == pytest.approx(3.0, abs=0.1)
    second = prepare(video, cache)
    assert second == first
    assert calls == {"shots": 1, "transcribe": 1}

    renamed = tmp_path / "b.mp4"
    renamed.write_bytes(video.read_bytes())
    prepare(renamed, cache)
    assert calls == {"shots": 1, "transcribe": 1}

    monkeypatch.setattr(episode_mod, "PREPROCESS_VERSION", episode_mod.PREPROCESS_VERSION + 1)
    prepare(video, cache)
    assert calls == {"shots": 2, "transcribe": 2}


def test_prepare_rebuilds_corrupt_cache(tmp_path, monkeypatch):
    video = make_video(tmp_path / "a.mp4", with_audio=False)
    cache = tmp_path / "cache"
    calls = []
    monkeypatch.setattr(episode_mod, "detect_shots", lambda p: calls.append(1) or [shot(0, 0.0, 3.0)])
    monkeypatch.setattr(episode_mod, "transcribe", lambda p: [])
    prepare(video, cache)
    (cache_file,) = cache.glob("*.json")
    cache_file.write_text("{not json")
    ep = prepare(video, cache)
    assert len(calls) == 2
    assert not ep.has_audio and ep.lines == []
    assert Episode.model_validate_json(cache_file.read_text()) == ep


def test_prepare_real_synthetic_video_without_audio(tmp_path):
    video = make_video(tmp_path / "a.mp4", with_audio=False)
    ep = prepare(video, tmp_path / "cache")
    assert not ep.has_audio
    assert ep.lines == []
    assert len(ep.shots) == 2
    assert ep.shot_at(0.5).index == 0 and ep.shot_at(2.0).index == 1


def test_shot_frames_stay_inside_shot(tmp_path):
    video = make_video(tmp_path / "a.mp4", with_audio=False)
    red = shot(0, 0.0, 1.5)
    frames = shot_frames(video, red, n=3, height=120)
    assert len(frames) == 3
    times = [t for t, _ in frames]
    assert times == sorted(times)
    assert 0.0 < times[0] < 0.3 and 1.2 < times[-1] < 1.5
    for _, jpeg in frames:
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        assert img.height == 120
        r, g, b = img.getpixel((img.width // 2, img.height // 2))
        assert r > 150 and b < 100

    blue = shot(1, 1.5, 3.0)
    for _, jpeg in shot_frames(video, blue, n=3, height=120):
        r, g, b = Image.open(io.BytesIO(jpeg)).convert("RGB").getpixel((60, 60))
        assert b > 150 and r < 100


def test_shot_frames_single_is_middle(tmp_path):
    video = make_video(tmp_path / "a.mp4", with_audio=False)
    ((t, _),) = shot_frames(video, shot(0, 0.0, 1.5), n=1, height=64)
    assert t == pytest.approx(0.75)
