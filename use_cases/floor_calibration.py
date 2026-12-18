"""Pilot-run noise-floor calibration before freezing a benchmark rubric.

A benchmark maintainer is about to freeze the rubric for two mature tasks in
which the best systems already sit within measurement noise of the attainable
limit: document triage accuracy (limit 99 percent after a label-noise audit)
and spam screening false-positive rate (limit 0.1 percent). Each metric's
noise floor ``f`` decides how much a sub-noise wobble near the limit can move
a score. The floors are derived from repeated pilot seeds and binomial sampling
error with ``verification.metrics.calibrate``, frozen into
``verification.schema`` objects, and then audited by scoring hundreds of
simulated re-runs of six candidate systems with ``verification.evaluate``.

The audit compares three floor policies on the same re-run measurements:
an epsilon floor (no noise model), the calibrated floor, and a very large
floor that makes the score nearly linear in the gap.
"""
import copy
import math
import random
from statistics import fmean, pstdev, stdev

from verification.evaluate import evaluate
from verification.metrics import calibrate
from verification.schema import parse_tasks
from use_cases._stats import (
    check_int, check_name, check_real, kendall_tau_scores, materialize,
)

SLUG = "floor_calibration"
TITLE = "Pilot-run noise-floor calibration before freezing a benchmark rubric"
SUMMARY = ("Derives each metric's noise floor from repeated pilot seeds and binomial "
           "sampling error, freezes the rubric, and audits how stable and how "
           "discriminating frontier scores are across simulated re-runs.")
DEFAULT_SEED = 20261205
DEFAULT_RUNS = 200
EPSILON_FLOOR = 1e-9
NEAR_LINEAR_FLOOR = 1e6
PILOT_REPEATS = 5

SPEC = (
    {"task": "document_triage", "metric": "accuracy", "direction": "max",
     "skill": 0.0, "limit": 99.0, "seed_sd": 0.25, "pilot_level": 98.0,
     "test_sizes": {"contracts": 1500, "invoices": 2500, "emails": 4000}},
    {"task": "spam_screening", "metric": "false_positive_rate", "direction": "min",
     "skill": 20.0, "limit": 0.1, "seed_sd": 0.05, "pilot_level": 0.8,
     "test_sizes": {"newsletters": 3000, "transactional": 5000}},
)

# True per-task level of each candidate system, listed best first.
SYSTEMS = (
    ("orion", {"document_triage": 98.9, "spam_screening": 0.15}),
    ("pulsar", {"document_triage": 98.5, "spam_screening": 0.30}),
    ("quasar", {"document_triage": 98.0, "spam_screening": 0.50}),
    ("rigel", {"document_triage": 97.2, "spam_screening": 0.80}),
    ("sirius", {"document_triage": 96.0, "spam_screening": 1.50}),
    ("tycho", {"document_triage": 93.0, "spam_screening": 3.00}),
)


def sampling_error(rate_percent, n):
    """Binomial standard error, in percentage points, of a rate measured on ``n`` items."""
    p = check_real("rate_percent", rate_percent) / 100.0
    check_int("n", n, 1, 10**12)
    if not 0.0 <= p <= 1.0:
        raise ValueError("rate_percent must lie in [0, 100]")
    return 100.0 * math.sqrt(p * (1.0 - p) / n)


def calibrate_floor(pilot, test_sizes):
    """Calibrate one metric's floor from pilot repeats per setting.

    ``pilot`` maps setting -> repeated measurements (at least two, in percent);
    ``test_sizes`` maps the same settings -> evaluation-set size. Each setting
    gets ``calibrate(repeats, binomial SE at the pilot mean)``, i.e. the largest
    of epsilon, the sample standard deviation and the sampling error. The
    metric's single frozen floor is the largest per-setting value, so no
    setting is scored more finely than its noise allows.
    """
    if not isinstance(pilot, dict) or not isinstance(test_sizes, dict):
        raise ValueError("pilot and test_sizes must be mappings of setting -> data")
    if not pilot or set(pilot) != set(test_sizes):
        raise ValueError("pilot and test_sizes must cover the same nonempty settings")
    for sid in pilot:
        check_name("setting", sid)
    per_setting = {}
    for sid in sorted(pilot):
        repeats = [check_real("pilot measurement", v) for v in materialize(pilot[sid], "repeats")]
        if len(repeats) < 2:
            raise ValueError(f"setting {sid!r} needs at least two pilot repeats")
        level = fmean(repeats)
        se = sampling_error(min(100.0, max(0.0, level)), test_sizes[sid])
        per_setting[sid] = {"pilot_mean": level, "pilot_sd": stdev(repeats),
                            "sampling_error": se, "floor": calibrate(repeats, se)}
    return {"floor": max(v["floor"] for v in per_setting.values()),
            "per_setting": per_setting}


def _check_spec(spec):
    rows = materialize(spec, "spec")
    if not rows:
        raise ValueError("spec must describe at least one task")
    out = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each spec row must be a mapping")
        need = {"task", "metric", "direction", "skill", "limit", "seed_sd",
                "pilot_level", "test_sizes"}
        if set(row) != need:
            raise ValueError(f"spec rows need exactly {sorted(need)}")
        item = copy.deepcopy(row)
        check_name("task", item["task"])
        check_name("metric", item["metric"])
        check_real("seed_sd", item["seed_sd"], positive=True)
        check_real("pilot_level", item["pilot_level"])
        sizes = item["test_sizes"]
        if not isinstance(sizes, dict) or not sizes:
            raise ValueError("test_sizes must be a nonempty mapping")
        for sid, n in sizes.items():
            check_name("setting", sid)
            check_int("test size", n, 1, 10**12)
        out.append(item)
    if len({r["task"] for r in out}) != len(out):
        raise ValueError("repeated task identifiers in spec")
    return out


def _check_systems(systems, spec):
    rows = materialize(systems, "systems")
    if len(rows) < 2:
        raise ValueError("need at least two systems to audit ranking stability")
    names, out = set(), []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 2 or not isinstance(row[1], dict):
            raise ValueError("each system must be a (name, {task: true level}) pair")
        name = check_name("system", row[0])
        if name in names:
            raise ValueError(f"repeated system identifier {name!r}")
        names.add(name)
        if set(row[1]) != {s["task"] for s in spec}:
            raise ValueError(f"system {name!r} must give a level for every task")
        out.append((name, {t: check_real("true level", v) for t, v in row[1].items()}))
    return out


def pilot_runs(spec, seed):
    """Simulate the maintainer's repeated pilot seeds of the current reference system."""
    rng = random.Random(f"{seed}/pilot")
    pilot = {}
    for row in spec:
        pilot[row["task"]] = {
            sid: [_measure(rng, row["pilot_level"], row["seed_sd"]) for _ in range(PILOT_REPEATS)]
            for sid in sorted(row["test_sizes"])}
    return pilot


def _measure(rng, level, sd):
    return min(100.0, max(0.0, rng.gauss(level, sd)))


def freeze_rubric(spec, floors):
    """Build evaluator-owned rubric rows with one frozen floor per metric."""
    rows = []
    for row in spec:
        rows.append({"name": row["task"], "settings": sorted(row["test_sizes"]),
                     "metrics": [{"name": row["metric"], "direction": row["direction"],
                                  "skill": row["skill"], "limit": row["limit"],
                                  "floor": floors[row["task"]]}],
                     "bounds": []})
    return rows


def simulate_reruns(spec, systems, runs, seed):
    """Draw ``runs`` independent re-run result files per system (seed plus sampling noise)."""
    rng = random.Random(f"{seed}/reruns")
    draws = []
    for _ in range(runs):
        batch = []
        for name, levels in systems:
            results = []
            for row in spec:
                level = levels[row["task"]]
                settings = []
                for sid in sorted(row["test_sizes"]):
                    noise = math.hypot(row["seed_sd"], sampling_error(
                        min(100.0, max(0.0, level)), row["test_sizes"][sid]))
                    settings.append({"id": sid,
                                     "values": {row["metric"]: _measure(rng, level, noise)}})
                results.append({"task": row["task"], "settings": settings})
            batch.append({"method": name, "results": results})
        draws.append(batch)
    return draws


def audit_policy(tasks, draws, true_order):
    """Score every re-run under one frozen rubric and summarise stability."""
    task_tuple = tuple(materialize(tasks, "tasks"))
    if not task_tuple:
        raise ValueError("tasks must be nonempty")
    draw_list = materialize(draws, "draws")
    if not draw_list:
        raise ValueError("draws must be nonempty")
    names = [check_name("system", n) for n in materialize(true_order, "true_order")]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("true_order must contain at least two unique system identifiers")
    expected = set(names)
    scores = {n: [] for n in names}
    beyond = total = 0
    for batch_idx, raw_batch in enumerate(draw_list):
        batch = materialize(raw_batch, "draw batch")
        seen = set()
        batch_scores = {}
        for sub in batch:
            if not isinstance(sub, dict):
                raise ValueError(f"draw {batch_idx}: submission must be a mapping")
            method = sub.get("method")
            if not isinstance(method, str) or method not in expected:
                raise ValueError(f"draw {batch_idx}: unknown system {method!r}")
            if method in seen:
                raise ValueError(f"draw {batch_idx}: duplicate system {method!r}")
            seen.add(method)
            ev = evaluate(task_tuple, sub)
            batch_scores[method] = ev["score"]
            for task_detail in ev["tasks"].values():
                for setting_detail in task_detail["settings"].values():
                    for metric_detail in setting_detail.get("metrics", {}).values():
                        total += 1
                        beyond += bool(metric_detail["review"])
        if seen != expected:
            missing = sorted(expected - seen)
            raise ValueError(f"draw {batch_idx}: missing systems {missing}")
        for n in names:
            scores[n].append(batch_scores[n])
    means = {n: fmean(scores[n]) for n in names}
    sds = {n: pstdev(scores[n]) for n in names}
    pairs = list(zip(names, names[1:]))
    snr = []
    for a, b in pairs:
        pooled = math.sqrt((sds[a] ** 2 + sds[b] ** 2) / 2)
        snr.append((means[a] - means[b]) / pooled if pooled > 0 else math.inf)
    finite = all(math.isfinite(x) for x in snr)
    flips = sum(1 for i in range(len(draw_list)) for a, b in pairs if scores[a][i] <= scores[b][i])
    taus = [kendall_tau_scores({n: scores[n][i] for n in names}, names)
            for i in range(len(draw_list))]
    return {
        "mean_score": {n: round(means[n], 4) for n in names},
        "rerun_sd": {n: round(sds[n], 4) for n in names},
        "frontier_rerun_sd": round(fmean([sds[n] for n in names[:2]]), 4),
        "frontier_spread": round(means[names[0]] - means[names[-1]], 4),
        # None when some adjacent pair shows zero re-run spread (ratio undefined).
        "min_adjacent_snr": round(min(snr), 4) if finite else None,
        "mean_adjacent_snr": round(fmean(snr), 4) if finite else None,
        "adjacent_flip_rate": round(flips / (len(draw_list) * len(pairs)), 4),
        "mean_kendall_tau": round(fmean(taus), 4),
        "beyond_limit_rate": beyond / total if total else 0.0,
    }


def audit(spec=SPEC, systems=SYSTEMS, runs=DEFAULT_RUNS, seed=DEFAULT_SEED):
    """Calibrate floors from pilot repeats, freeze the rubric and audit three floor policies."""
    check_int("seed", seed, 0, 2**63 - 1)
    check_int("runs", runs, 2, 100_000)
    spec = _check_spec(spec)
    systems = _check_systems(systems, spec)
    pilot = pilot_runs(spec, seed)
    calibration = {row["task"]: calibrate_floor(pilot[row["task"]], row["test_sizes"])
                   for row in spec}
    floors = {
        "epsilon": {t: EPSILON_FLOOR for t in calibration},
        "calibrated": {t: c["floor"] for t, c in calibration.items()},
        "near_linear": {t: NEAR_LINEAR_FLOOR for t in calibration},
    }
    draws = simulate_reruns(spec, systems, runs, seed)
    true_order = [name for name, _ in systems]
    policies = {}
    for policy, policy_floors in floors.items():
        tasks = parse_tasks(freeze_rubric(spec, policy_floors))
        policies[policy] = audit_policy(tasks, draws, true_order)
    return {"calibration": calibration, "floors": floors, "policies": policies,
            "frozen_rubric": freeze_rubric(spec, floors["calibrated"]),
            "true_order": true_order,
            "beyond_limit_rate": policies["calibrated"]["beyond_limit_rate"]}


def run(seed=DEFAULT_SEED, runs=DEFAULT_RUNS):
    """Run the calibration audit on the bundled two-task scenario."""
    report = audit(SPEC, SYSTEMS, runs, seed)
    pol = report["policies"]
    eps, cal, lin = pol["epsilon"], pol["calibrated"], pol["near_linear"]
    metrics = {
        "runs": runs,
        "systems": len(report["true_order"]),
        "calibrated_floor": {t: round(c["floor"], 6) for t, c in report["calibration"].items()},
        "frontier_rerun_sd": {p: pol[p]["frontier_rerun_sd"] for p in pol},
        "frontier_spread": {p: pol[p]["frontier_spread"] for p in pol},
        "min_adjacent_snr": {p: pol[p]["min_adjacent_snr"] for p in pol},
        "adjacent_flip_rate": {p: pol[p]["adjacent_flip_rate"] for p in pol},
        "mean_kendall_tau": {p: pol[p]["mean_kendall_tau"] for p in pol},
        "frontier_volatility_reduction_vs_epsilon":
            round(eps["frontier_rerun_sd"] / cal["frontier_rerun_sd"], 3),
        "frontier_spread_gain_vs_near_linear":
            round(cal["frontier_spread"] / lin["frontier_spread"], 3),
        "beyond_limit_rate": round(report["beyond_limit_rate"], 4),
    }
    return {"slug": SLUG, "title": TITLE, "summary": SUMMARY, "seed": seed,
            "metrics": metrics, "result": report}
