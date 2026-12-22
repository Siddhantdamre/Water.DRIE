"""Planning: how much water has to be saved, per day, to keep a reservoir above a line?

A forecast says "70% chance of crossing". An operator needs the next sentence: "save 1,900 acre-feet
a day from Monday and the chance drops to 10%; wait a month and it takes twice that".

For one storage path x(1..H), saving c per day from day d+1 lifts day k by c*(k-d). The smallest
saving that keeps the path at or above the line L is therefore exact, with no search:

    c(path) = max over k > d of (L - x(k)) / (k - d),  floored at 0
              infinite if the path is already below L at some k <= d (waiting that long is too late)

Doing this for every analog-year path gives a distribution of required savings, and the saving for
"at most a% risk" is a quantile of it.

Assumes saved water stays in the reservoir (no spill, no extra evaporation). Units follow the series.
"""
from __future__ import annotations

import math

import numpy as np


def required_saving(paths: np.ndarray, line: float, delay: int = 0) -> np.ndarray:
    """Smallest constant daily saving, per path, that keeps it at or above `line`."""
    paths = np.atleast_2d(paths)
    h = paths.shape[1]
    if not 0 <= delay < h:
        raise ValueError("delay must be between 0 and horizon - 1")
    k = np.arange(1, h + 1)
    c = np.max((line - paths[:, delay:]) / (k[delay:] - delay), axis=1)
    c = np.maximum(c, 0.0)
    if delay:
        c[(paths[:, :delay] < line).any(axis=1)] = math.inf
    return c


def saving_for_risk(c: np.ndarray, risk: float) -> float:
    """Smallest saving that leaves at most `risk` of the paths below the line."""
    c = np.sort(np.asarray(c, float))
    n = len(c)
    keep = min(n, max(1, math.ceil((1 - risk) * n - 1e-9)))
    return float(c[keep - 1])


def price_of_waiting(paths: np.ndarray, line: float, risk: float, delays: list[int]) -> list[dict]:
    """The same promise, started later."""
    out = []
    for d in delays:
        c = saving_for_risk(required_saving(paths, line, d), risk)
        days = paths.shape[1] - d
        out.append({"start_in_days": d, "per_day": c, "total": c * days if math.isfinite(c) else math.inf})
    return out
