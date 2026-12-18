"""Benchmark the practical use cases with wall-clock timing and peak memory.

Usage::

    python -m benchmarks.bench_use_cases [--json] [--runs N] [--seed S]

Every timed loop receives fixtures that were built beforehand, so only the
operation under test is measured. Timings use ``time.perf_counter``; peak
memory comes from a separate ``tracemalloc`` pass so tracing overhead never
inflates the latency numbers. Solution-quality metrics are deterministic for a
given seed.
"""
import argparse
import json
import sys
import time
import tracemalloc

from use_cases import floor_calibration as fc
from use_cases import leaderboard_intake as li
from use_cases._stats import percentile
from verification.schema import parse_tasks

DEFAULT_RUNS = 20
INTAKE_SCALES = (1, 4, 16)
RERUN_SCALES = (50, 200, 800)


def _measure(fn, runs):
    """Time ``fn`` ``runs`` times after one warm-up call; return (stats, last output)."""
    out = fn()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        out = fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.stop()
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        if was_tracing:
            tracemalloc.start()
    ordered = sorted(samples)
    mean = sum(samples) / len(samples)
    stats = {
        "runs": runs,
        "mean_ms": round(mean, 4),
        "p50_ms": round(percentile(ordered, 50), 4),
        "p95_ms": round(percentile(ordered, 95), 4),
        "ops_per_sec": round(1000.0 / mean, 2) if mean > 0 else 0.0,
        "peak_memory_kb": round(peak / 1024.0, 2),
    }
    return stats, out


def _replicate(submissions, factor, references):
    """Clone every non-reference file ``factor`` times under new method identifiers."""
    batch = list(submissions)
    for i in range(1, factor):
        for sub in submissions:
            if isinstance(sub, dict) and sub.get("method") not in references:
                clone = json.loads(json.dumps(sub))
                clone["method"] = f"{sub['method']}-copy{i}"
                batch.append(clone)
    return batch


def bench_leaderboard_intake(runs, seed):
    scenario = li.build_scenario(seed)
    subs = scenario["submissions"]
    refs = li.LATE_REFERENCES
    solution, board = _measure(lambda: li.intake(li.RUBRIC, subs, refs), runs)
    baseline, naive = _measure(lambda: li.raw_percentage_leaderboard(li.RUBRIC, subs), runs)
    # Sanity: both rules saw the same batch; the full rule quarantined the invalid files.
    if len(board["accepted"]) + len(board["quarantined"]) != len(subs) or len(naive) != len(subs):
        raise RuntimeError("leaderboard benchmark sanity check failed")
    base_scores = {r["method"]: r["score"] for r in board["leaderboard"]}
    scaling = []
    scale_runs = max(5, runs // 2)
    for factor in INTAKE_SCALES:
        batch = _replicate(subs, factor, refs)
        stats, out = _measure(lambda b=batch: li.intake(li.RUBRIC, b, refs), scale_runs)
        bstats, _ = _measure(lambda b=batch: li.raw_percentage_leaderboard(li.RUBRIC, b),
                             scale_runs)
        for row in out["leaderboard"]:
            original = row["method"].split("-copy")[0]
            if row["score"] != base_scores[original]:
                raise RuntimeError("cloned submission scored differently from its original")
        scaling.append({"submissions": len(batch), "mean_ms": stats["mean_ms"],
                        "p95_ms": stats["p95_ms"],
                        "us_per_submission": round(1000.0 * stats["mean_ms"] / len(batch), 3),
                        "baseline_mean_ms": bstats["mean_ms"]})
    m = li.run(seed)["metrics"]
    quality = {k: m[k] for k in ("accepted", "quarantined", "missing_settings",
                                 "penalized_settings", "gaming_paid_off",
                                 "mean_rank_gain_from_gaming", "specialist_rank",
                                 "reference_addition_max_score_shift", "top_method")}
    return {"slug": li.SLUG, "operation": "validate, quarantine and rank 14 result files",
            **solution,
            "baseline": {"name": "raw_percentage_leaderboard (no validation)", **baseline},
            "scaling": scaling, "quality_metrics": quality}


def bench_floor_calibration(runs, seed):
    spec = fc._check_spec(fc.SPEC)
    systems = fc._check_systems(fc.SYSTEMS, spec)
    order = [name for name, _ in systems]
    pilot = fc.pilot_runs(spec, seed)
    calib_stats, calibration = _measure(
        lambda: {r["task"]: fc.calibrate_floor(pilot[r["task"]], r["test_sizes"]) for r in spec},
        runs)
    floors = {"epsilon": {t: fc.EPSILON_FLOOR for t in calibration},
              "calibrated": {t: c["floor"] for t, c in calibration.items()},
              "near_linear": {t: fc.NEAR_LINEAR_FLOOR for t in calibration}}
    tasks = {p: parse_tasks(fc.freeze_rubric(spec, f)) for p, f in floors.items()}
    draws = {n: fc.simulate_reruns(spec, systems, n, seed) for n in RERUN_SCALES}
    default = fc.DEFAULT_RUNS
    if default not in draws:
        draws[default] = fc.simulate_reruns(spec, systems, default, seed)
    solution, cal = _measure(lambda: fc.audit_policy(tasks["calibrated"], draws[default], order),
                             runs)
    baseline, eps = _measure(lambda: fc.audit_policy(tasks["epsilon"], draws[default], order),
                             runs)
    lin = fc.audit_policy(tasks["near_linear"], draws[default], order)
    if cal["frontier_rerun_sd"] >= eps["frontier_rerun_sd"]:
        raise RuntimeError("calibrated floor did not reduce frontier volatility")
    scaling = []
    scale_runs = max(5, runs // 2)
    for n in RERUN_SCALES:
        stats, _ = _measure(lambda d=draws[n]: fc.audit_policy(tasks["calibrated"], d, order),
                            scale_runs)
        files = n * len(systems)
        scaling.append({"reruns": n, "scored_files": files, "mean_ms": stats["mean_ms"],
                        "p95_ms": stats["p95_ms"],
                        "us_per_file": round(1000.0 * stats["mean_ms"] / files, 3)})
    pol = {"epsilon": eps, "calibrated": cal, "near_linear": lin}
    quality = {
        "reruns": default,
        "calibrated_floor": {t: round(f, 6) for t, f in floors["calibrated"].items()},
        "frontier_rerun_sd": {p: v["frontier_rerun_sd"] for p, v in pol.items()},
        "frontier_spread": {p: v["frontier_spread"] for p, v in pol.items()},
        "min_adjacent_snr": {p: v["min_adjacent_snr"] for p, v in pol.items()},
        "adjacent_flip_rate": {p: v["adjacent_flip_rate"] for p, v in pol.items()},
    }
    return {"slug": fc.SLUG,
            "operation": f"score {default * len(systems)} re-run files under the calibrated rubric",
            **solution,
            "baseline": {"name": "same audit under the epsilon floor", **baseline},
            "calibration_step": calib_stats,
            "scaling": scaling, "quality_metrics": quality}


def run(runs=DEFAULT_RUNS, seed=None):
    if type(runs) is not int or not 1 <= runs <= 1000:
        raise ValueError("runs must be an integer between 1 and 1000")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed must be a non-negative integer")
    li_seed = li.DEFAULT_SEED if seed is None else seed
    fc_seed = fc.DEFAULT_SEED if seed is None else seed
    return {"python": sys.version.split()[0],
            "benchmarks": [bench_leaderboard_intake(runs, li_seed),
                           bench_floor_calibration(runs, fc_seed)]}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.bench_use_cases",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS,
                        help=f"timed repetitions per benchmark (1-1000, default {DEFAULT_RUNS})")
    parser.add_argument("--seed", type=int, default=None,
                        help="override every scenario seed (non-negative)")
    args = parser.parse_args(argv)
    try:
        report = run(args.runs, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=True))
        return 0
    print(f"{'use case':<20} {'mean ms':>9} {'p50 ms':>9} {'p95 ms':>9} {'ops/s':>9} {'peak KB':>9}")
    for b in report["benchmarks"]:
        print(f"{b['slug']:<20} {b['mean_ms']:>9.3f} {b['p50_ms']:>9.3f} {b['p95_ms']:>9.3f} "
              f"{b['ops_per_sec']:>9.1f} {b['peak_memory_kb']:>9.1f}")
        base = b["baseline"]
        print(f"  baseline: {base['name']}: mean {base['mean_ms']:.3f} ms")
        if "calibration_step" in b:
            c = b["calibration_step"]
            print(f"  calibration: mean {c['mean_ms']:.3f} ms, peak {c['peak_memory_kb']:.1f} KB")
        scales = ", ".join(
            f"{s.get('submissions', s.get('scored_files'))} files -> {s['mean_ms']:.2f} ms"
            for s in b["scaling"])
        print(f"  scaling: {scales}")
        print(f"  quality: {json.dumps(b['quality_metrics'], sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
