import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Note:
    time: float
    text: str
    replies: list[str] = field(default_factory=list)


@dataclass
class Unit:
    series: str
    episode: str
    version: int
    video_path: Path
    notes: list[Note]
    split: str

    @property
    def key(self) -> str:
        return f"{self.series}/{self.episode}/v{self.version}"


def load_units(
    split: str, data_root: Path = Path("data"), confirm_holdout: bool = False
) -> list[Unit]:
    if split not in ("dev", "holdout"):
        raise ValueError(f"unsupported split {split!r}, expected 'dev' or 'holdout'")
    if split == "holdout" and not confirm_holdout:
        raise PermissionError(
            "holdout split is locked: pass confirm_holdout=True (--confirm-holdout) to load it"
        )
    data_root = Path(data_root)
    listing = json.loads((data_root / "_analysis" / "split.json").read_text())
    units: list[Unit] = []
    for entry in listing[split]:
        series, episode = entry.split("/", 1)
        folder = data_root / series / episode
        raw = json.loads((folder / "notes.json").read_text())
        for version in raw["versions"]:
            notes = [
                Note(n["time"], n["text"], list(n.get("replies") or []))
                for n in version["notes"]
            ]
            if notes:
                units.append(
                    Unit(series, episode, version["version"], folder / version["video"], notes, split)
                )
    return units


def video_duration(path: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())
