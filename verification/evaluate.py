"""Score absolute measurements before introducing any references."""
import math
from statistics import fmean
from .schema import fields, parse_submission, unique
from .metrics import term, violation


def setting(task, values):
    if values is None:
        return {"score": 0.0, "failure": "missing measurement"}
    try:
        fields(values, [m.name for m in task.metrics + task.bounds])
        metrics, overruns = {}, {}
        scale = max(m.weight for m in task.metrics)
        weights = [m.weight / scale for m in task.metrics]
        for m in task.metrics:
            val, flag = term(m, values[m.name])
            metrics[m.name] = {"value": values[m.name], "score": val, "review": flag}
        for b in task.bounds:
            over = violation(b, values[b.name])
            if not math.isfinite(over):
                raise ValueError("overrun outside representable range")
            overruns[b.name] = over
        raw = fmean([m["score"] for m in metrics.values()], weights)
        penalty = math.exp(-sum(overruns.values()))
        return {"score": raw * penalty, "metrics": metrics, "base": raw,
                "overruns": overruns, "penalty": penalty}
    except (OverflowError, ValueError, TypeError) as exc:
        return {"score": 0.0, "failure": str(exc)}


def evaluate(tasks, submission):
    tasks = tuple(tasks)
    unique(t.name for t in tasks)
    data = parse_submission(tasks, submission)
    details = {}
    for task in tasks:
        evidence = {sid: setting(task, data.get((task.name, sid))) for sid in task.settings}
        scores = [v["score"] for v in evidence.values()]
        details[task.name] = {"settings": evidence, "score": 100 * fmean(scores),
                              "best_setting": 100 * max(scores)}
    return {"method": submission["method"], "tasks": details,
            "score": fmean(t["score"] for t in details.values()),
            "naive": fmean(t["best_setting"] for t in details.values())}


def compare(tasks, methods, references):
    tasks = tuple(tasks)
    if isinstance(references, (str, bytes)):
        raise ValueError("references must be a collection of identifiers")
    scored = [evaluate(tasks, method) for method in methods]
    names = unique(row["method"] for row in scored)
    if not references or not set(references) <= set(names):
        raise ValueError("expected known reference identifiers")
    for task in tasks:
        anchor = max(r["tasks"][task.name]["score"] for r in scored if r["method"] in references)
        for row in scored:
            item = row["tasks"][task.name]
            item["margin"] = item["score"] - anchor
    return sorted(scored, key=lambda row: (-row["score"], row["method"]))
