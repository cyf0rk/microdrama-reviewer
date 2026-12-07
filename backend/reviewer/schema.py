from typing import Literal

from pydantic import BaseModel, model_validator

Category = Literal[
    "character_consistency",
    "continuity",
    "visual_defect",
    "audio",
    "story",
    "clarity",
    "pacing",
    "shot_choice",
    "performance",
    "dialogue",
]


def format_timecode(seconds: float) -> str:
    tenths = round(seconds * 10)
    minutes, rest = divmod(tenths, 600)
    return f"{minutes}:{rest / 10:04.1f}"


class Issue(BaseModel):
    time: float
    timecode: str = ""
    category: Category
    description: str
    severity: Literal["critical", "minor"]
    confidence: float | None = None
    source: str | None = None

    @model_validator(mode="after")
    def _fill_timecode(self) -> "Issue":
        if not self.timecode:
            self.timecode = format_timecode(self.time)
        return self
