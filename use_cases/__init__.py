"""Practical, offline use cases built on the ``verification`` scoring package.

Run ``python -m use_cases`` for a text summary or ``python -m use_cases --json``
for the full structured output.
"""
from use_cases import floor_calibration, leaderboard_intake

USE_CASES = (leaderboard_intake, floor_calibration)


def run_all(seed=None):
    """Run every use case; ``seed`` overrides each module's default seed."""
    out = []
    for module in USE_CASES:
        out.append(module.run() if seed is None else module.run(seed=seed))
    return {"use_cases": out}
