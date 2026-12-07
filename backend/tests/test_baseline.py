import io
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from reviewer import model
from reviewer.baseline import review_naive
from reviewer.frames import label_frame, sample_frames, tile_frames
from reviewer.model import set_fake_responses


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "v.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=320x568:d=6:r=10",
            "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )
    return path


def test_sample_frames_spacing_and_cap(video):
    frames = sample_frames(video, every_s=2.0, max_frames=60, height=200)
    assert [t for t, _ in frames] == [0.0, 2.0, 4.0]
    assert all(j[:2] == b"\xff\xd8" for _, j in frames)
    assert len(sample_frames(video, every_s=0.5, max_frames=4)) <= 4


def test_label_frame_returns_jpeg(video):
    _, jpeg = sample_frames(video, max_frames=1)[0]
    labeled = label_frame(jpeg, "0:01.0")
    assert labeled[:2] == b"\xff\xd8" and labeled != jpeg


def test_tile_frames_packs_four_per_sheet(video):
    jpeg = sample_frames(video, max_frames=1, height=200)[0][1]
    sheets = tile_frames([jpeg] * 5)
    sizes = [Image.open(io.BytesIO(s)).size for s in sheets]
    w, h = Image.open(io.BytesIO(jpeg)).size
    assert sizes == [(2 * w, 2 * h), (2 * w, h)]


def test_review_naive_clamps_times(video):
    reply = {
        "issues": [
            {"time": -3, "category": "story", "description": "a", "severity": "critical"},
            {"time": 99, "category": "continuity", "description": "b", "severity": "minor"},
            {"time": 2.5, "category": "pacing", "description": "c", "severity": "minor"},
        ]
    }
    set_fake_responses(json.dumps(reply))
    issues = review_naive(video, "fake:m")
    assert [i.time for i in issues][0] == 0.0
    assert issues[1].time == pytest.approx(6.0, abs=0.5)
    assert issues[2].time == 2.5
    assert issues[0].severity == "critical" and issues[0].source == "naive"
    assert len(model.FAKE_CALLS[0]["images"]) == 1
