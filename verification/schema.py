"""Parse an evaluator-owned rubric separately from untrusted results."""
from dataclasses import dataclass
import math


def number(x):
    if type(x) not in (int, float):
        raise ValueError("expected a finite real number")
    try:
        value = float(x)
    except OverflowError:
        raise ValueError("expected a finite real number") from None
    if not math.isfinite(value):
        raise ValueError("expected a finite real number")
    return value


def key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty identifier")
    return value


def fields(obj, expected):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"expected precisely {sorted(expected)}")


def unique(names):
    ids = tuple(key(n) for n in names)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("empty or repeated identifiers")
    return ids


@dataclass(frozen=True)
class Metric:
    name: str
    direction: str
    skill: float
    limit: float
    floor: float
    weight: float = 1.0

    def __post_init__(self):
        key(self.name)
        for attr in ("skill", "limit", "floor", "weight"):
            number(getattr(self, attr))
        if self.direction not in ("max", "min") or min(self.floor, self.weight) <= 0:
            raise ValueError("bad direction, floor or weight")
        gap = (self.limit - self.skill) * (1 if self.direction == "max" else -1)
        if not math.isfinite(gap) or gap <= 0:
            raise ValueError("invalid skill and limit ordering")


@dataclass(frozen=True)
class Bound:
    name: str
    side: str
    limit: float
    tolerance: float

    def __post_init__(self):
        key(self.name)
        number(self.limit)
        if self.side not in ("upper", "lower") or number(self.tolerance) <= 0:
            raise ValueError("bad bound")


@dataclass(frozen=True)
class Task:
    name: str
    settings: tuple[str, ...]
    metrics: tuple[Metric, ...]
    bounds: tuple[Bound, ...] = ()

    def __post_init__(self):
        key(self.name)
        if isinstance(self.settings, str):
            raise ValueError("settings must be a sequence of names")
        object.__setattr__(self, "settings", unique(self.settings))
        object.__setattr__(self, "metrics", tuple(self.metrics))
        object.__setattr__(self, "bounds", tuple(self.bounds))
        if not all(isinstance(m, Metric) for m in self.metrics) or \
                not all(isinstance(b, Bound) for b in self.bounds):
            raise ValueError("expected Metric and Bound objects")
        unique([m.name for m in self.metrics] + [b.name for b in self.bounds])
        if not self.metrics:
            raise ValueError("a task needs a metric")


def parse_tasks(rows):
    tasks = []
    for row in rows:
        fields(row, ("name", "settings", "metrics", "bounds"))
        tasks.append(Task(row["name"], row["settings"],
                          tuple(Metric(**m) for m in row["metrics"]),
                          tuple(Bound(**b) for b in row["bounds"])))
    unique(t.name for t in tasks)
    return tuple(tasks)


def parse_submission(tasks, data):
    fields(data, ("method", "results"))
    key(data["method"])
    valid = {t.name: t.settings for t in tasks}
    seen, measurements = set(), {}
    if not isinstance(data["results"], list):
        raise ValueError("expected a result list")
    for row in data["results"]:
        fields(row, ("task", "settings"))
        name = key(row["task"])
        if name in seen or name not in valid:
            raise ValueError("duplicate or unknown task")
        seen.add(name)
        if not isinstance(row["settings"], list):
            raise ValueError("expected a setting list")
        for item in row["settings"]:
            if not isinstance(item, dict) or set(item) - {"id", "values"}:
                raise ValueError("invalid setting envelope")
            sid = key(item.get("id"))
            if sid not in valid[name] or (name, sid) in measurements:
                raise ValueError("duplicate or unknown setting")
            measurements[name, sid] = item.get("values")
    return measurements
