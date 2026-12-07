import subprocess
from pathlib import Path

import pytest

from reviewer.shots import Shot, detect_shots, make_detector, scan

FPS = 30


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, capture_output=True)


def solid_video(path: Path, segments: list[tuple[str, float]], audio: bool = False) -> Path:
    parts = path.parent / (path.stem + "_parts")
    parts.mkdir()
    listing = []
    for i, (color, seconds) in enumerate(segments):
        seg = parts / f"{i}.mp4"
        ffmpeg(
            "-f", "lavfi", "-i", f"color=c={color}:s=320x240:r={FPS}:d={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "1", str(seg),
        )
        listing.append(f"file '{seg}'")
    (parts / "list.txt").write_text("\n".join(listing))
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(parts / "list.txt"), "-c", "copy", str(path))
    return path


def assert_contiguous(shots: list[Shot], duration: float) -> None:
    assert shots[0].start == 0
    assert shots[-1].end == pytest.approx(duration, abs=0.05)
    for a, b in zip(shots, shots[1:]):
        assert a.end == b.start
    assert [s.index for s in shots] == list(range(len(shots)))


def test_cuts_between_solid_colors(tmp_path):
    video = solid_video(tmp_path / "a.mp4", [("red", 2.0), ("blue", 1.5), ("green", 2.5)])
    shots = detect_shots(video)
    assert len(shots) == 3
    assert [round(s.start, 1) for s in shots] == [0.0, 2.0, 3.5]
    assert_contiguous(shots, 6.0)
    assert shots[0].duration == pytest.approx(2.0, abs=0.05)
    assert not any(s.is_black for s in shots)
    assert all(s.motion < 0.5 for s in shots)


def test_short_shot_is_kept(tmp_path):
    video = solid_video(tmp_path / "a.mp4", [("red", 1.5), ("blue", 0.4), ("green", 1.5)])
    shots = detect_shots(video)
    assert len(shots) == 3
    assert shots[1].duration == pytest.approx(0.4, abs=0.07)
    assert_contiguous(shots, 3.4)


def test_cut_between_dark_similar_shots(tmp_path):
    video = solid_video(tmp_path / "a.mp4", [("0x180000", 1.5), ("0x000018", 1.5)])
    shots = detect_shots(video)
    assert len(shots) == 2
    assert shots[1].start == pytest.approx(1.5, abs=0.05)
    assert all(s.is_black for s in shots)


def test_black_shot_flagged(tmp_path):
    video = solid_video(tmp_path / "a.mp4", [("red", 1.5), ("black", 1.5), ("blue", 1.5)])
    shots = detect_shots(video)
    assert [s.is_black for s in shots] == [False, True, False]
    assert shots[1].brightness < 12
    assert shots[0].brightness > 12


def test_fast_motion_does_not_split(tmp_path):
    video = tmp_path / "m.mp4"
    ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=s=320x240:r={FPS}:d=4",
        "-vf", "hue=h=t*90,rotate=t*3:ow=320:oh=240", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    )
    shots = detect_shots(video)
    assert len(shots) == 1
    assert shots[0].motion > 1.0
    assert_contiguous(shots, 4.0)


def test_motion_excludes_the_cut_itself(tmp_path):
    video = solid_video(tmp_path / "a.mp4", [("white", 1.5), ("black", 1.5)])
    shots = detect_shots(video)
    assert len(shots) == 2
    assert all(s.motion == pytest.approx(0.0, abs=0.5) for s in shots)


def test_lighting_flash_is_not_a_cut(tmp_path):
    video = tmp_path / "f.mp4"
    ffmpeg(
        "-f", "lavfi", "-i", f"testsrc2=s=320x240:r={FPS}:d=4",
        "-vf", "colorbalance=rs=0.9:rm=0.9:rh=0.9:bs=-0.9:bm=-0.9:bh=-0.9:gs=-0.9:gm=-0.9:gh=-0.9:enable='between(t,1.5,2)'",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    )
    scanned = scan(video, {"content": make_detector("content", FPS)})
    assert scanned.cuts["content"] and set(scanned.cuts["content"]) <= scanned.flashes
    assert len(detect_shots(video)) == 1


def test_shot_duration():
    shot = Shot(index=0, start=1.0, end=3.5, motion=0.0, brightness=100.0, is_black=False)
    assert shot.duration == 2.5
