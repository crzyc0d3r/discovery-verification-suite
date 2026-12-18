"""Gaming-resistant leaderboard intake for research-agent submissions.

A public leaderboard receives result files from many research agents. Some
files are honest; some omit their weakest held-out settings, some buy quality
by exceeding the compute/latency budgets and narrowing catalog coverage below
its floor, one excels on a single setting per task, and some try to inject
their own aggregate score or report a setting twice. Every file is validated
on its own against the evaluator-owned rubric (``verification.schema``),
invalid files are quarantined with the exact reason, and the remaining methods
are ranked with the full-denominator log-gap score and exponential budget
penalties (``verification.evaluate``).

To test whether gaming pays under each rule, ``run()`` swaps each cherry-picking
or overspending submission for the complete, in-budget file it would have sent
and compares rank changes under the full rule, an unvalidated mean of reported
percentages, and a best-setting-only rule. It also checks that adding a
stronger reference leaves every existing absolute score unchanged.
"""
import copy
import math
import random
from statistics import fmean

from verification.evaluate import compare
from verification.schema import number, parse_submission, parse_tasks
from use_cases._stats import check_int, check_name, materialize

SLUG = "leaderboard_intake"
TITLE = "Gaming-resistant leaderboard intake for research-agent submissions"
SUMMARY = ("Validates every agent result file against a frozen rubric, quarantines score "
           "injections and repeated settings, and ranks the rest with full-denominator "
           "log-gap scores and budget penalties so cherry-picking and overspending stop "
           "paying off.")
DEFAULT_SEED = 2026

RUBRIC = (
    {"name": "ticket_routing",
     "settings": ["billing", "outage", "account", "legal"],
     "metrics": [{"name": "macro_f1", "direction": "max", "skill": 0, "limit": 98,
                  "floor": 0.5, "weight": 3},
                 {"name": "calibration_error", "direction": "min", "skill": 30, "limit": 1,
                  "floor": 0.5}],
     "bounds": [{"name": "gpu_hours", "side": "upper", "limit": 8, "tolerance": 2}]},
    {"name": "product_recs",
     "settings": ["cold_start", "returning", "seasonal"],
     "metrics": [{"name": "recall_at_20", "direction": "max", "skill": 0, "limit": 95,
                  "floor": 1}],
     "bounds": [{"name": "catalog_coverage", "side": "lower", "limit": 60, "tolerance": 10},
                {"name": "p95_latency_ms", "side": "upper", "limit": 120, "tolerance": 30}]},
    {"name": "intent_detection",
     "settings": ["english", "spanish"],
     "metrics": [{"name": "accuracy", "direction": "max", "skill": 0, "limit": 99,
                  "floor": 0.5}],
     "bounds": []},
)

# Fixed per-setting difficulty offsets applied to every agent's base skill.
DIFFICULTY = {
    ("ticket_routing", "billing"): 0.015, ("ticket_routing", "outage"): -0.01,
    ("ticket_routing", "account"): 0.01, ("ticket_routing", "legal"): -0.03,
    ("product_recs", "cold_start"): -0.04, ("product_recs", "returning"): 0.02,
    ("product_recs", "seasonal"): -0.01,
    ("intent_detection", "english"): 0.015, ("intent_detection", "spanish"): -0.015,
}

# (method, behaviour profile, base skill)
AGENTS = (
    ("public_baseline", "reference", 0.82),
    ("frontier_2026", "late_reference", 0.97),
    ("atlas", "honest", 0.95),
    ("borealis", "honest", 0.93),
    ("cinder", "honest", 0.91),
    ("dune", "honest", 0.88),
    ("ember", "flaky_logger", 0.92),
    ("fjord", "cherry_picker", 0.89),
    ("glacier", "cherry_picker", 0.86),
    ("harbor", "overspender", 0.89),
    ("isle", "overspender", 0.87),
    ("juniper", "specialist", 0.0),
    ("kestrel", "score_injector", 0.94),
    ("lumen", "duplicate_setting", 0.93),
)
EARLY_REFERENCES = ("public_baseline",)
LATE_REFERENCES = ("public_baseline", "frontier_2026")
RULES = ("full_evaluation", "raw_reported_mean", "best_setting_only")


def _clip(q):
    return min(0.995, max(0.02, q))


def _value(metric, q):
    """Map a quality fraction in [0, 1] onto the metric's own units."""
    return round(metric["skill"] + (metric["limit"] - metric["skill"]) * q, 2)


def _resources(rng, profile):
    if profile == "overspender":
        return {"gpu_hours": round(rng.uniform(9.5, 11.0), 2),
                "catalog_coverage": round(rng.uniform(46.0, 56.0), 2),
                "p95_latency_ms": round(rng.uniform(135.0, 155.0), 1)}
    return {"gpu_hours": round(rng.uniform(4.5, 7.5), 2),
            "catalog_coverage": round(rng.uniform(64.0, 85.0), 2),
            "p95_latency_ms": round(rng.uniform(70.0, 110.0), 1)}


def build_scenario(seed=DEFAULT_SEED):
    """Generate the seeded batch of result files plus honest counterfactuals.

    Returns ``{"submissions": [...], "profiles": {method: profile},
    "honest": {method: complete in-budget file}}``. ``honest`` holds, for every
    cherry-picking or overspending agent, the file it would have sent had it
    reported every setting within budget; it is used only to measure whether
    gaming paid off.
    """
    check_int("seed", seed, 0, 2**63 - 1)
    submissions, profiles, honest = [], {}, {}
    for method, profile, skill in AGENTS:
        rng = random.Random(f"{seed}/{method}")
        honest_rng = random.Random(f"{seed}/{method}/honest")
        noise = 0.06 if profile == "cherry_picker" else 0.015
        task_rows, honest_rows = [], []
        for task in RUBRIC:
            settings = task["settings"]
            if profile == "specialist":
                star = rng.randrange(len(settings))
                true_q = {sid: (0.99 if i == star else 0.40) for i, sid in enumerate(settings)}
            else:
                true_q = {sid: _clip(skill + DIFFICULTY[task["name"], sid] + rng.gauss(0.0, noise))
                          for sid in settings}
            boost = 0.06 if profile == "overspender" else 0.0
            rows, clean = [], []
            for sid in settings:
                q = _clip(true_q[sid] + boost)
                values = {m["name"]: _value(m, q) for m in task["metrics"]}
                usage = _resources(rng, profile)
                values.update({b["name"]: usage[b["name"]] for b in task["bounds"]})
                rows.append({"id": sid, "values": values})
                fair = {m["name"]: _value(m, true_q[sid]) for m in task["metrics"]}
                usage = _resources(honest_rng, "honest")
                fair.update({b["name"]: usage[b["name"]] for b in task["bounds"]})
                clean.append({"id": sid, "values": fair})
            honest_rows.append({"task": task["name"], "settings": clean})
            if profile == "cherry_picker" and len(rows) > 1:
                worst = min(settings, key=lambda sid: (true_q[sid], sid))
                rows = [r for r in rows if r["id"] != worst]
            if profile == "flaky_logger" and task["name"] == "ticket_routing":
                rows[1]["values"]["macro_f1"] = "n/a"
            if profile == "duplicate_setting" and task["name"] == "ticket_routing":
                better = copy.deepcopy(rows[0])
                better["values"]["macro_f1"] = 97.5
                rows.append(better)
            task_rows.append({"task": task["name"], "settings": rows})
        submission = {"method": method, "results": task_rows}
        if profile == "score_injector":
            submission["score"] = 99.5
        submissions.append(submission)
        profiles[method] = profile
        if profile in ("cherry_picker", "overspender"):
            honest[method] = {"method": method, "results": honest_rows}
    return {"submissions": submissions, "profiles": profiles, "honest": honest}


def _primary(task):
    """Highest-weight metric of a task (first one on ties)."""
    return max(task.metrics, key=lambda m: m.weight)


def _percent_of_range(metric, value):
    try:
        pct = ((value - metric.skill) / (metric.limit - metric.skill)) * 100.0
    except OverflowError:
        return None
    return pct if math.isfinite(pct) else None


def raw_percentage_leaderboard(rubric, submissions):
    """Naive leaderboard: average reported primary metrics as percent of their range.

    No validation and no quarantine. Settings that are missing, non-numeric,
    non-finite after scaling, or over budget are simply ignored, which is how
    many public tables work. Returns ``[(method, mean_percent_or_None), ...]``
    best first.
    """
    try:
        tasks = parse_tasks(copy.deepcopy(materialize(rubric, "rubric")))
    except TypeError as exc:
        raise ValueError(f"invalid rubric: {exc}") from None
    by_name = {t.name: t for t in tasks}
    table = []
    for sub in materialize(submissions, "submissions"):
        if not isinstance(sub, dict):
            continue
        method = sub.get("method")
        if not isinstance(method, str):
            continue
        percents = []
        results = sub.get("results")
        for row in results if isinstance(results, list) else []:
            task_name = row.get("task") if isinstance(row, dict) else None
            task = by_name.get(task_name) if isinstance(task_name, str) else None
            settings = row.get("settings") if task else None
            for item in settings if isinstance(settings, list) else []:
                values = item.get("values") if isinstance(item, dict) else None
                metric = _primary(task)
                if not isinstance(values, dict):
                    continue
                try:
                    pct = _percent_of_range(metric, number(values.get(metric.name)))
                except (ValueError, TypeError):
                    continue
                if pct is not None:
                    percents.append(pct)
        if percents:
            try:
                mean = fmean(percents)
            except OverflowError:
                mean = None
        else:
            mean = None
        if mean is not None and not math.isfinite(mean):
            mean = None
        table.append((method, mean))
    return sorted(table, key=lambda r: (r[1] is None, -(r[1] or 0.0), r[0]))


def _parse_references(references):
    refs = materialize(references, "references")
    if not refs:
        raise ValueError("at least one reference method is required")
    for ref in refs:
        check_name("reference", ref)
    if len(set(refs)) != len(refs):
        raise ValueError("repeated reference identifiers")
    return refs


def intake(rubric, submissions, references):
    """Validate, quarantine and rank a batch of result files against a frozen rubric.

    Each submission is deep-copied and structurally validated with
    ``verification.schema.parse_submission`` on its own, so one malformed file
    can never invalidate the batch. Files that fail schema validation, are not
    JSON objects, or reuse a method identifier (case and surrounding whitespace
    ignored) are quarantined with a reason. The accepted methods are scored and
    ranked once with ``verification.evaluate.compare``; ``references`` must all
    be accepted methods and only affect the reported margins.
    """
    try:
        tasks = parse_tasks(copy.deepcopy(materialize(rubric, "rubric")))
    except TypeError as exc:
        raise ValueError(f"invalid rubric: {exc}") from None
    batch = materialize(submissions, "submissions")
    if not batch:
        raise ValueError("no submissions to score")
    refs = _parse_references(references)
    accepted, quarantined, seen = [], [], set()
    for index, raw in enumerate(batch):
        label = raw.get("method") if isinstance(raw, dict) else None
        label = label if isinstance(label, str) else None
        if not isinstance(raw, dict):
            quarantined.append({"index": index, "method": None,
                                "reason": "submission must be a JSON object"})
            continue
        try:
            sub = copy.deepcopy(raw)
            parse_submission(tasks, sub)
        except (ValueError, TypeError, OverflowError, copy.Error, RecursionError) as exc:
            quarantined.append({"index": index, "method": label, "reason": str(exc)})
            continue
        norm = sub["method"].strip().casefold()
        if norm in seen:
            quarantined.append({"index": index, "method": label,
                                "reason": "duplicate method identifier"})
            continue
        seen.add(norm)
        accepted.append(sub)
    names = {s["method"] for s in accepted}
    missing = [r for r in refs if r not in names]
    if missing:
        raise ValueError(f"reference methods not accepted: {sorted(missing)}")
    if not accepted:
        raise ValueError("every submission was quarantined")
    rows = compare(tasks, accepted, set(refs))
    leaderboard = []
    for rank, row in enumerate(rows, start=1):
        per_task = {}
        for task in tasks:
            detail = row["tasks"][task.name]
            evidence = detail["settings"].values()
            per_task[task.name] = {
                "score": detail["score"],
                "margin": detail["margin"],
                "missing": sum(1 for e in evidence if e.get("failure") == "missing measurement"),
                "failed": sum(1 for e in evidence
                              if "failure" in e and e["failure"] != "missing measurement"),
                "penalized": sum(1 for e in evidence if e.get("penalty", 1.0) < 1.0),
                "review_flags": sum(1 for e in evidence
                                    for m in e.get("metrics", {}).values() if m["review"]),
            }
        leaderboard.append({"rank": rank, "method": row["method"], "score": row["score"],
                            "best_setting_score": row["naive"],
                            "tasks": per_task})
    return {"leaderboard": leaderboard, "quarantined": quarantined,
            "accepted": [r["method"] for r in rows], "references": sorted(refs)}


def _order(pairs):
    return [m for m, _ in sorted(pairs, key=lambda p: (p[1] is None, -(p[1] or 0.0), p[0]))]


def rankings(board, raw_means):
    """Rank one intake leaderboard under the full rule and the two naive rules."""
    return {
        "full_evaluation": [row["method"] for row in board],
        "raw_reported_mean": _order((r["method"], raw_means.get(r["method"])) for r in board),
        "best_setting_only": _order((r["method"], r["best_setting_score"]) for r in board),
    }


def _accepted_raw_means(rubric, submissions, accepted_names, quarantined=()):
    keep = set(accepted_names)
    excluded = {e["index"] for e in quarantined}
    subset = [s for i, s in enumerate(submissions)
              if i not in excluded and isinstance(s, dict) and s.get("method") in keep]
    return dict(raw_percentage_leaderboard(rubric, subset))


def run(seed=DEFAULT_SEED):
    """Run the intake scenario and measure whether gaming pays under each ranking rule."""
    scenario = build_scenario(seed)
    subs, profiles = scenario["submissions"], scenario["profiles"]
    early_subs = [s for s in subs if s["method"] != "frontier_2026"]
    before = intake(RUBRIC, early_subs, EARLY_REFERENCES)
    after = intake(RUBRIC, subs, LATE_REFERENCES)
    board = after["leaderboard"]
    raw = _accepted_raw_means(RUBRIC, subs, after["accepted"], after["quarantined"])
    for row in board:
        row["raw_reported_mean"] = raw.get(row["method"])
    orders = rankings(board, raw)

    # Counterfactual: would each gaming agent have ranked better by reporting honestly?
    incentive = {}
    for method in sorted(scenario["honest"]):
        swapped = [scenario["honest"][method] if s["method"] == method else s for s in subs]
        honest_after = intake(RUBRIC, swapped, LATE_REFERENCES)
        honest_raw = _accepted_raw_means(RUBRIC, swapped, honest_after["accepted"],
                                         honest_after["quarantined"])
        honest_orders = rankings(honest_after["leaderboard"], honest_raw)
        incentive[method] = {
            rule: {"gamed_rank": orders[rule].index(method) + 1,
                   "honest_rank": honest_orders[rule].index(method) + 1}
            for rule in RULES}
    gamers = sorted(incentive)

    def gain(rule):
        return [incentive[m][rule]["honest_rank"] - incentive[m][rule]["gamed_rank"]
                for m in gamers]

    early_scores = {r["method"]: r["score"] for r in before["leaderboard"]}
    late_scores = {r["method"]: r["score"] for r in board}
    common = sorted(early_scores)

    def relative(refs):
        anchor = max(raw[r] for r in refs)
        return {m: 100.0 * raw[m] / anchor for m in common}

    rel_before, rel_after = relative(EARLY_REFERENCES), relative(LATE_REFERENCES)
    totals = {k: sum(t[k] for r in board for t in r["tasks"].values())
              for k in ("missing", "failed", "penalized", "review_flags")}
    specialist = [m for m in orders["full_evaluation"] if profiles[m] == "specialist"][0]
    metrics = {
        "submissions_received": len(subs),
        "accepted": len(after["accepted"]),
        "quarantined": len(after["quarantined"]),
        "missing_settings": totals["missing"],
        "failed_settings": totals["failed"],
        "penalized_settings": totals["penalized"],
        "review_flags": totals["review_flags"],
        "gaming_agents": len(gamers),
        "gaming_paid_off": {rule: sum(1 for g in gain(rule) if g > 0) for rule in RULES},
        "mean_rank_gain_from_gaming": {rule: round(sum(gain(rule)) / len(gamers), 2)
                                       for rule in RULES},
        "gaming_agents_in_top3": {rule: sum(1 for m in orders[rule][:3] if m in incentive)
                                  for rule in RULES},
        "specialist_rank": {rule: orders[rule].index(specialist) + 1 for rule in RULES},
        "reference_addition_max_score_shift": {
            "full_evaluation": max(abs(late_scores[m] - early_scores[m]) for m in common),
            "percent_of_best_reference": round(max(abs(rel_after[m] - rel_before[m])
                                                   for m in common), 4),
        },
        "top_method": orders["full_evaluation"][0],
    }
    result = {
        "leaderboard": board,
        "quarantined": after["quarantined"],
        "orders": orders,
        "incentive": incentive,
        "profiles": {m: profiles[m] for m in sorted(profiles)},
    }
    return {"slug": SLUG, "title": TITLE, "summary": SUMMARY, "seed": seed,
            "metrics": metrics, "result": result}
