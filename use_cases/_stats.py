"""Small validation and ranking helpers shared by the use-case modules."""
import math
from collections.abc import Iterable, Mapping


def check_int(name, value, low, high):
    """Return ``value`` if it is a real ``int`` (not ``bool``) in ``[low, high]``."""
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")
    return value


def check_real(name, value, positive=False):
    """Return ``value`` as a float if it is a finite real number (never ``bool``)."""
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError:
        raise ValueError(f"{name} is outside the representable range") from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if positive and out <= 0:
        raise ValueError(f"{name} must be positive")
    return out


def check_name(name, value):
    """Return a nonblank string identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def materialize(value, name):
    """Turn a list, tuple or one-shot iterable into a list, rejecting text and mappings."""
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Iterable):
        raise ValueError(f"{name} must be a list or other iterable of items")
    return list(value)


def kendall_tau_scores(score_by_name, reference_order):
    """Kendall tau-a between finite numeric scores (higher is better) and ``reference_order``.

    Tied scores contribute zero (neither concordant nor discordant) so the
    correlation is invariant to how tied names sort alphabetically.
    """
    if not isinstance(score_by_name, Mapping):
        raise ValueError("score_by_name must be a mapping")
    order = materialize(reference_order, "reference_order")
    try:
        unique_order = set(order)
    except TypeError:
        raise ValueError("reference_order items must be hashable") from None
    if len(order) < 2 or len(unique_order) != len(order):
        raise ValueError("reference_order must contain at least two unique items")
    if set(score_by_name) != unique_order:
        raise ValueError("score_by_name must match reference_order items")
    scores = {name: check_real("score", score_by_name[name]) for name in order}
    concordant = discordant = 0
    n = len(order)
    for i in range(n):
        for j in range(i + 1, n):
            sa, sb = scores[order[i]], scores[order[j]]
            if sa > sb:
                concordant += 1
            elif sa < sb:
                discordant += 1
    return (concordant - discordant) / (n * (n - 1) / 2)


def percentile(sorted_values, q):
    """Nearest-rank percentile of an already sorted, nonempty sequence for ``0 < q <= 100``."""
    values = materialize(sorted_values, "sorted_values")
    if not values:
        raise ValueError("percentile of an empty sequence")
    q_val = check_real("q", q)
    if not 0.0 < q_val <= 100.0:
        raise ValueError("q must be in (0, 100]")
    rank = max(1, min(len(values), math.ceil(q_val / 100 * len(values))))
    return values[rank - 1]
