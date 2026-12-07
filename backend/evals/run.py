import argparse
import json
import random
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from evals.dataset import Unit, load_units, video_duration
from evals.judge import make_judge
from evals.match import MatchResult, match
from evals.random_baseline import random_expectation, random_issues
from reviewer.baseline import review_naive
from reviewer.director import review_episode
from reviewer.model import USAGE, ModelError, model_for
from reviewer.pipeline import NAMES, review_detectors
from reviewer.schema import Issue, format_timecode
from reviewer.watcher import review_video

System = Callable[[Unit], list[Issue]]


def make_systems(args: argparse.Namespace) -> dict[str, System]:
    def random_system(unit: Unit) -> list[Issue]:
        rng = random.Random(f"{args.seed}/{unit.key}")
        return random_issues(args.k, video_duration(unit.video_path), rng)

    def naive_system(unit: Unit) -> list[Issue]:
        return review_naive(unit.video_path, args.detector_model)

    def pipeline_system(unit: Unit) -> list[Issue]:
        return review_detectors(unit.video_path, args.detectors, args.detector_model)

    def director_system(unit: Unit) -> list[Issue]:
        return review_episode(unit.video_path)

    def watcher_system(unit: Unit) -> list[Issue]:
        return review_video(unit.video_path)

    return {
        "random": random_system, "naive": naive_system, "pipeline": pipeline_system,
        "director": director_system, "watcher": watcher_system,
    }


def by_source(issues_hit: list[Issue], issues_missed: list[Issue]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for hit, group in ((1, issues_hit), (0, issues_missed)):
        for i in group:
            if i.source:
                row = out.setdefault(i.source, {"issues": 0, "hits": 0})
                row["issues"] += 1
                row["hits"] += hit
    return out


def unit_metrics(unit: Unit, result: MatchResult, rand_recall: float, rand_precision: float) -> dict:
    return {
        "key": unit.key,
        "notes": result.n_notes,
        "issues": result.n_issues,
        "matched": len(result.pairs),
        "recall": result.recall,
        "precision": result.precision,
        "mean_abs_dt": result.mean_abs_dt,
        "judged": result.judged,
        "random_recall": rand_recall,
        "random_precision": rand_precision,
        "lift": result.recall - rand_recall,
        "matched_timecodes": [
            {"issue": i.timecode, "note": format_timecode(n.time)} for i, n, _ in result.pairs
        ],
        "issue_list": [i.model_dump() | {"matched": True} for i, _, _ in result.pairs]
        + [i.model_dump() | {"matched": False} for i in result.extra_issues],
        "missed_timecodes": [format_timecode(n.time) for n in result.missed_notes],
        "extra_timecodes": [i.timecode for i in result.extra_issues],
        "by_source": by_source([i for i, _, _ in result.pairs], result.extra_issues),
    }


def failed_row(unit: Unit, error: str, system_s: float) -> dict:
    return {
        "key": unit.key,
        "notes": len(unit.notes),
        "issues": 0,
        "matched": 0,
        "recall": 0.0,
        "precision": 0.0,
        "mean_abs_dt": 0.0,
        "judged": False,
        "random_recall": 0.0,
        "random_precision": 0.0,
        "lift": 0.0,
        "failed": True,
        "error": error,
        "system_s": system_s,
    }


def sum_sources(rows: list[dict]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        for name, c in r.get("by_source", {}).items():
            row = out.setdefault(name, {"issues": 0, "hits": 0})
            row["issues"] += c["issues"]
            row["hits"] += c["hits"]
    return out


def totals(rows: list[dict]) -> dict:
    notes = sum(r["notes"] for r in rows)
    issues = sum(r["issues"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    rand_hits = sum(r["random_recall"] * r["notes"] for r in rows)
    rand_prec_hits = sum(r["random_precision"] * r["issues"] for r in rows)
    recall = matched / notes if notes else 0.0
    rand_recall = rand_hits / notes if notes else 0.0
    return {
        "key": "TOTAL",
        "notes": notes,
        "issues": issues,
        "matched": matched,
        "recall": recall,
        "precision": matched / issues if issues else 0.0,
        "random_recall": rand_recall,
        "random_precision": rand_prec_hits / issues if issues else 0.0,
        "lift": recall - rand_recall,
        "failed_units": sum(1 for r in rows if r.get("failed")),
        "by_source": sum_sources(rows),
    }


def print_table(rows: list[dict]) -> None:
    width = max(len(r["key"]) for r in rows)
    head = f"{'unit':<{width}} {'notes':>5} {'iss':>4} {'hit':>4} {'rec':>5} {'prec':>5} {'rRec':>5} {'rPrec':>5} {'lift':>6}"
    print(head)
    print("-" * len(head))
    for r in rows:
        if r.get("failed"):
            print(f"{r['key']:<{width}} {r['notes']:>5} {'FAILED':>4}")
            continue
        print(
            f"{r['key']:<{width}} {r['notes']:>5} {r['issues']:>4} {r['matched']:>4} "
            f"{r['recall']:>5.2f} {r['precision']:>5.2f} {r['random_recall']:>5.2f} "
            f"{r['random_precision']:>5.2f} {r['lift']:>+6.2f}"
        )
        if r.get("by_source"):
            sources = ", ".join(f"{n} {c['hits']}/{c['issues']}" for n, c in sorted(r["by_source"].items()))
            print(f"{'':<{width}}   by source (hits/issues): {sources}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals")
    parser.add_argument("--split", choices=["dev", "holdout"], required=True)
    parser.add_argument("--confirm-holdout", action="store_true")
    parser.add_argument("--system", default="random")
    parser.add_argument("--tol", type=float, default=3.0)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--data", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--judge", action="store_true", help="confirm timecode matches with an LLM judge")
    parser.add_argument("--detector-model", default=None, help="overrides DETECTOR_MODEL")
    parser.add_argument(
        "--detectors", default=None, help=f"comma separated subset for --system pipeline, default all of {','.join(NAMES)}"
    )
    parser.add_argument("--judge-model", default=None, help="overrides JUDGE_MODEL")
    args = parser.parse_args()
    args.detector_model = args.detector_model or model_for("detector")
    args.judge_model = args.judge_model or model_for("judge")

    args.detectors = [n.strip() for n in args.detectors.split(",") if n.strip()] if args.detectors else None
    unknown = [n for n in args.detectors or [] if n not in NAMES]
    if unknown:
        parser.error(f"unknown detector(s) {unknown}, choose from {sorted(NAMES)}")

    systems = make_systems(args)
    if args.system not in systems:
        parser.error(f"unknown system {args.system!r}, choose from {sorted(systems)}")
    system = systems[args.system]

    started = time.monotonic()
    try:
        units = load_units(args.split, Path(args.data), args.confirm_holdout)
    except PermissionError as e:
        parser.exit(2, f"error: {e}\n")

    judge = make_judge(args.judge_model) if args.judge else None
    USAGE.reset()
    rows = []
    for unit in units:
        unit_started = time.monotonic()
        try:
            issues = system(unit)
            system_s = time.monotonic() - unit_started
            result = match(issues, unit.notes, args.tol, judge)
            rand_recall, rand_precision = random_expectation(
                unit.notes, video_duration(unit.video_path), len(issues), args.tol, seed=args.seed
            )
        except ModelError as e:
            rows.append(failed_row(unit, str(e)[:300], time.monotonic() - unit_started))
            continue
        row = unit_metrics(unit, result, rand_recall, rand_precision)
        row["system_s"] = system_s
        rows.append(row)

    total = totals(rows)
    print_table(rows + [total])
    if args.judge:
        print("rRec/rPrec: random baseline, timecode only (no judge), an upper bound for free hits")
    failures = [r for r in rows if r.get("failed")]
    if failures:
        print(f"\n{len(failures)} unit(s) FAILED (counted as 0 issues in totals):")
        for r in failures:
            print(f"  {r['key']}: {r['error']}")
    elapsed = time.monotonic() - started

    now = datetime.now(timezone.utc)
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    out = runs / f"{stamp}_{args.system}_{args.split}.json"
    out.write_text(
        json.dumps(
            {
                "args": vars(args),
                "models": {"detector": args.detector_model, "judge": args.judge_model if args.judge else None},
                "judged": args.judge,
                "random_baseline": "timecode_only_no_judge",
                "units": rows,
                "totals": total,
                "usage": USAGE.totals(),
                "usage_records": USAGE.records,
                "elapsed_s": elapsed,
            },
            indent=2,
        )
    )
    with (runs / "log.md").open("a") as log:
        log.write(
            f"- {stamp} system={args.system} split={args.split} judged={args.judge} tol={args.tol} "
            f"notes={total['notes']} issues={total['issues']} matched={total['matched']} "
            f"recall={total['recall']:.3f} precision={total['precision']:.3f} lift={total['lift']:+.3f} failed={total['failed_units']}\n"
        )
    print(f"\nwrote {out}\nelapsed {elapsed:.1f}s")
