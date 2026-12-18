"""Noise-adjusted log-gap transform with stable arithmetic at small floors."""
import math
from statistics import stdev
from .schema import number


def calibrate(repeats, sampling_error, epsilon=1e-9):
    values = list(map(number, repeats))
    if len(values) < 2 or number(sampling_error) < 0 or number(epsilon) <= 0:
        raise ValueError("invalid calibration data")
    return max(number(epsilon), stdev(values), number(sampling_error))


def log_ratio(gap, floor):
    if gap == 0:
        return 0.0
    if gap > floor:
        return math.log(gap) - math.log(floor) + math.log1p(floor / gap)
    return math.log1p(gap / floor)


def term(metric, value):
    sign = 1 if metric.direction == "max" else -1
    gap = sign * (metric.limit - number(value))
    if gap <= 0:
        return 1.0, gap < 0
    span = sign * (metric.limit - metric.skill)
    if gap >= span:
        return 0.0, False
    scale = log_ratio(span, metric.floor)
    ratio = log_ratio(gap, metric.floor) / scale if scale else gap / span
    return min(1.0, max(0.0, 1 - ratio)), False


def violation(bound, value):
    sign = 1 if bound.side == "upper" else -1
    return max(0.0, sign * (number(value) - bound.limit) / bound.tolerance)
