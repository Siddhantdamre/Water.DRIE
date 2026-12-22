"""Accounting: a storage ledger that balances, and the price of acting on a forecast.

ledger()   opening + gains - draws = closing, month by month, next to the usual change for that month.
           Only storage is measured, so gains and draws are NET daily changes, not inflow and release.
value()    cost-loss accounting (Richardson 2000; Murphy 1977). Acting costs C, an unprotected
           crossing costs L. Acting is worth it when P >= C/L, so the right warning level is the user's
           cost ratio, not 50%. Value 1 = perfect forecast, 0 = no better than always or never acting.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from .reservoir import Series


def _month_starts(start: dt.date, months: int) -> list[dt.date]:
    out, y, m = [], start.year, start.month
    for _ in range(months + 1):
        out.append(dt.date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def ledger(s: Series, start: dt.date, months: int) -> list[dict]:
    """One row per calendar month. Raises if a month has missing days: a ledger must balance."""
    marks = _month_starts(start, months)
    rows = []
    for a, b in zip(marks[:-1], marks[1:]):
        w = s.window(a.toordinal(), (b - a).days + 1)
        if np.isnan(w).any():
            raise ValueError(f"missing storage in {a:%Y-%m}")
        d = np.diff(w)
        usual = []
        for y in range(1986, a.year):
            a2 = dt.date(y, a.month, 1)
            b2 = dt.date(y + (b.year - a.year), b.month, 1)
            v = s.at(b2.toordinal()) - s.at(a2.toordinal())
            if np.isfinite(v):
                usual.append(v)
        change = float(w[-1] - w[0])
        med = float(np.median(usual)) if usual else None
        rows.append({"month": f"{a:%Y-%m}", "opening": float(w[0]), "gains": float(d[d > 0].sum()),
                     "draws": float(-d[d < 0].sum()), "closing": float(w[-1]), "change": change,
                     "usual_change": med, "versus_usual": change - med if med is not None else None})
    return rows


def value(p: np.ndarray, y: np.ndarray, ratio: float, act_at: float | None = None) -> float:
    """Relative economic value at cost/loss `ratio`. Acts when p >= act_at (default: the ratio)."""
    act = p >= (ratio if act_at is None else act_at)
    base = y.mean()
    spent = np.mean(np.where(act, ratio, y))        # in units of L
    ref = min(ratio, base)
    perfect = ratio * base
    return float((ref - spent) / (ref - perfect)) if ref > perfect else 0.0


def cheapest_plan(required: np.ndarray, days: int, price: float, loss: float) -> dict:
    """The daily saving with the lowest expected bill: water bought + chance of crossing * loss.

    `required` is plan.required_saving() over the ensemble. The bill rises with the saving except where
    a path is rescued, so the minimum sits at 0 or exactly at one path's requirement: check those.
    """
    c = np.asarray(required, float)
    best = None
    for s in np.unique(np.concatenate([[0.0], c[np.isfinite(c)]])):
        risk = float(np.mean(c > s))
        bill = {"per_day": float(s), "water_cost": float(s * days * price), "risk": risk,
                "expected_loss": risk * loss, "total": float(s * days * price + risk * loss)}
        if best is None or bill["total"] < best["total"] - 1e-9:
            best = bill
    best["do_nothing"] = float(np.mean(c > 0)) * loss
    return best
