import io
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from reviewer.schema import format_timecode


def duration_s(video_path: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def sample_frames(
    video_path: Path, every_s: float = 2.0, max_frames: int = 60, height: int = 448
) -> list[tuple[float, bytes]]:
    duration = duration_s(Path(video_path))
    step = max(every_s, duration / max_frames)
    times = [t * step for t in range(int(duration / step) + 1) if t * step < duration]
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, t in enumerate(times):
            out = Path(tmp) / f"{n:04d}.jpg"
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


def label_frame(jpeg: bytes, text: str) -> bytes:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=max(14, img.height // 20))
    except TypeError:
        font = ImageFont.load_default()
    box = draw.textbbox((6, 6), text, font=font)
    draw.rectangle((box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4), fill="black")
    draw.text((6, 6), text, fill="yellow", font=font)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def labeled_frames(video_path: Path, **kwargs) -> list[tuple[float, bytes]]:
    return [(t, label_frame(j, format_timecode(t))) for t, j in sample_frames(video_path, **kwargs)]


def tile_frames(jpegs: list[bytes], cols: int = 2, rows: int = 2) -> list[bytes]:
    # qwen3-vl spends about 1k tokens per image however small it is, so packing frames is free
    sheets = []
    for start in range(0, len(jpegs), cols * rows):
        imgs = [Image.open(io.BytesIO(j)) for j in jpegs[start : start + cols * rows]]
        w, h = imgs[0].size
        used_rows = -(-len(imgs) // cols)
        sheet = Image.new("RGB", (w * cols, h * used_rows))
        for n, img in enumerate(imgs):
            sheet.paste(img, (n % cols * w, n // cols * h))
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=85)
        sheets.append(buf.getvalue())
    return sheets
