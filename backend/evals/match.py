from collections.abc import Callable
from dataclasses import dataclass

from evals.dataset import Note
from reviewer.schema import Issue


@dataclass
class MatchResult:
    pairs: list[tuple[Issue, Note, float]]
    missed_notes: list[Note]
    extra_issues: list[Issue]
    n_notes: int
    n_issues: int
    judged: bool

    @property
    def recall(self) -> float:
        return len(self.pairs) / self.n_notes if self.n_notes else 0.0

    @property
    def precision(self) -> float:
        return len(self.pairs) / self.n_issues if self.n_issues else 0.0

    @property
    def mean_abs_dt(self) -> float:
        return sum(abs(dt) for _, _, dt in self.pairs) / len(self.pairs) if self.pairs else 0.0


def match(
    issues: list[Issue],
    notes: list[Note],
    tol: float = 3.0,
    judge: Callable[[Issue, Note], bool] | None = None,
) -> MatchResult:
    candidates = []
    for i, issue in enumerate(issues):
        for j, note in enumerate(notes):
            dt = issue.time - note.time
            if abs(dt) <= tol and (judge is None or judge(issue, note)):
                candidates.append((abs(dt), i, j, dt))
    candidates.sort()
    used_issues: set[int] = set()
    used_notes: set[int] = set()
    pairs = []
    for _, i, j, dt in candidates:
        if i in used_issues or j in used_notes:
            continue
        used_issues.add(i)
        used_notes.add(j)
        pairs.append((issues[i], notes[j], dt))
    return MatchResult(
        pairs=pairs,
        missed_notes=[n for j, n in enumerate(notes) if j not in used_notes],
        extra_issues=[x for i, x in enumerate(issues) if i not in used_issues],
        n_notes=len(notes),
        n_issues=len(issues),
        judged=judge is not None,
    )
