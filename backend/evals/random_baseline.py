import random

from evals.dataset import Note
from evals.match import match
from reviewer.schema import Issue


def random_issues(k: int, duration: float, rng: random.Random) -> list[Issue]:
    return [
        Issue(
            time=rng.uniform(0, duration),
            category="story",
            description="random",
            severity="minor",
            source="random",
        )
        for _ in range(k)
    ]


def random_expectation(
    notes: list[Note], duration: float, k: int, tol: float, trials: int = 2000, seed: int = 0
) -> tuple[float, float]:
    rng = random.Random(seed)
    recall = precision = 0.0
    for _ in range(trials):
        result = match(random_issues(k, duration, rng), notes, tol)
        recall += result.recall
        precision += result.precision
    return recall / trials, precision / trials
