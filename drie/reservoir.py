"""Probabilistic 'will this reservoir fall below a critical level?' forecasts on real storage records.

Data: California Data Exchange Center (CDEC) daily reservoir storage, sensor 15, 1985 onward
(public state data; fetched by drie/fetch.py, not committed).

Forecasts, issued on day t for the next H days:
  trend        extend the last 30 days' straight-line trend (what a news report does). Yes/no.
  climatology  add the average change seen from this calendar date in past years. Yes/no.
  analog       (Water.DRIE) one trajectory per past year: today's storage plus that year's change
               from the same calendar date (the ensemble-streamflow-prediction idea used by US river
               forecast centres, applied to storage). P(event) = share of trajectories that cross.
               The ensemble spread is widened by a factor chosen on the calibration years only.
Only years before the issue year are used as analogs, so every forecast is one that could have been
made at the time.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np

CAPACITY_AF = {  # official capacities, thousand acre-feet * 1000
    "SHA": 4552000, "ORO": 3537577, "CLE": 2447650, "NML": 2400000, "SNL": 2041000, "DNP": 2030000,
    "EXC": 1024600, "FOL": 977000, "PNF": 1000000, "BUL": 966000, "CMN": 417120, "MIL": 520500,
}
NAMES = {"SHA": "Shasta", "ORO": "Oroville", "CLE": "Trinity (Clair Engle)", "NML": "New Melones",
         "SNL": "San Luis", "DNP": "Don Pedro", "EXC": "McClure (Exchequer)", "FOL": "Folsom",
         "PNF": "Pine Flat", "BUL": "New Bullards Bar", "CMN": "Camanche", "MIL": "Millerton"}


def _ordinal(s: str) -> int:
    return dt.date(int(s[0:4]), int(s[4:6]), int(s[6:8])).toordinal()


def load_cdec(path: str | Path) -> tuple[int, np.ndarray]:
    """CDEC CSV -> (first ordinal day, daily values with NaN gaps; gaps up to 7 days interpolated)."""
    pts = {}
    for line in Path(path).read_text().splitlines()[1:]:
        f = line.split(",")
        if len(f) < 7:
            continue
        try:
            v = float(f[6])
        except ValueError:
            continue
        if v <= 0 and "STORAGE" in f[3]:
            continue  # CDEC uses 0/negative for missing storage on some days
        pts[_ordinal(f[4])] = v
    d0, d1 = min(pts), max(pts)
    x = np.full(d1 - d0 + 1, np.nan)
    for k, v in pts.items():
        x[k - d0] = v
    # interpolate short gaps only
    isn = np.isnan(x)
    idx = np.arange(len(x))
    if isn.any():
        good = ~isn
        interp = np.interp(idx, idx[good], x[good])
        run = 0
        for i in range(len(x)):
            run = run + 1 if isn[i] else 0
        # mark long gaps
        gap_len = np.zeros(len(x), int)
        i = 0
        while i < len(x):
            if isn[i]:
                j = i
                while j < len(x) and isn[j]:
                    j += 1
                gap_len[i:j] = j - i
                i = j
            else:
                i += 1
        x = np.where(isn & (gap_len <= 7), interp, x)
    return d0, x


def despike(x: np.ndarray, cap: float, tol: float = 0.05, half: int = 3) -> np.ndarray:
    """Drop readings more than tol*capacity away from the median of the surrounding week (logger
    glitches such as a day of zeros), then fill the holes by interpolation if they are short."""
    y = x.copy()
    n = len(x)
    for i in range(n):
        if np.isnan(x[i]):
            continue
        w = x[max(0, i - half): i + half + 1]
        w = w[~np.isnan(w)]
        if len(w) >= 3 and abs(x[i] - np.median(w)) > tol * cap:
            y[i] = np.nan
    good = ~np.isnan(y)
    idx = np.arange(n)
    filled = np.interp(idx, idx[good], y[good])
    # fill only holes up to 7 days
    out = y.copy()
    i = 0
    while i < n:
        if np.isnan(y[i]):
            j = i
            while j < n and np.isnan(y[j]):
                j += 1
            if j - i <= 7 and i > 0 and j < n:
                out[i:j] = filled[i:j]
            i = j
        else:
            i += 1
    return out


class Series:
    def __init__(self, d0: int, x: np.ndarray, cap: float | None = None):
        x = x.copy()
        start = dt.date(1986, 1, 1).toordinal()        # 1985 records are unreliable (e.g. Shasta)
        if d0 < start:
            x[: start - d0] = np.nan
        if cap:
            x[x < 0.005 * cap] = np.nan                  # a near-empty reading on these dams is a logger glitch
        self.d0, self.x = d0, (despike(x, cap) if cap else x)

    def at(self, ordinal: int) -> float:
        i = ordinal - self.d0
        return float(self.x[i]) if 0 <= i < len(self.x) else math.nan

    def window(self, start: int, n: int) -> np.ndarray:
        i = start - self.d0
        if i < 0 or i + n > len(self.x):
            return np.full(n, np.nan)
        return self.x[i:i + n]


def _same_day(year: int, ref: dt.date) -> int:
    day = min(ref.day, 28) if ref.month == 2 else ref.day
    return dt.date(year, ref.month, day).toordinal()


def analog_paths(s: Series, t: int, horizon: int, years: list[int]) -> np.ndarray:
    """One path per analog year: s(t) + (s_y(a+k) - s_y(a)), k = 1..horizon."""
    now = s.at(t)
    ref = dt.date.fromordinal(t)
    paths = []
    for y in years:
        a = _same_day(y, ref)
        w = s.window(a, horizon + 1)
        if np.isnan(w).any():
            continue
        paths.append(now + (w[1:] - w[0]))
    return np.array(paths)


def forecast(s: Series, t: int, horizon: int, thr: float, cap: float, years: list[int], inflate: float = 1.0) -> dict:
    """P(min level over the next `horizon` days <= thr) by three methods."""
    now = s.at(t)
    out = {"now": now}
    paths = analog_paths(s, t, horizon, years)
    if len(paths) >= 8:
        mean = paths.mean(axis=0)
        wide = np.clip(mean + inflate * (paths - mean), 0, cap)
        out["analog"] = float((wide.min(axis=1) <= thr).mean())
        out["climatology"] = float(np.clip(mean, 0, cap).min() <= thr)
    past = s.window(t - 29, 30)
    if not np.isnan(past).any():
        slope = np.polyfit(np.arange(30), past, 1)[0]
        out["trend"] = float(now + slope * horizon <= thr or now + slope <= thr)
    return out


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def evaluate(series: dict[str, Series], thr_frac: float, horizon: int, issue_years: range, inflate: float,
             step: int = 7, first_analog_year: int = 1986, calibrator=None, return_raw: bool = False) -> dict:
    """Weekly issue dates through each year; event = level at or below thr within `horizon` days,
    counted only when the reservoir is above thr on the issue date."""
    rec = {m: [] for m in ("analog", "climatology", "trend")}
    ys = []
    for code, s in series.items():
        cap = CAPACITY_AF[code]
        thr = thr_frac * cap
        for year in issue_years:
            analogs = [y for y in range(first_analog_year, year)]
            t = dt.date(year, 1, 1).toordinal()
            while t < dt.date(year + 1, 1, 1).toordinal():
                now = s.at(t)
                fut = s.window(t + 1, horizon)
                if np.isfinite(now) and now > thr and not np.isnan(fut).any():
                    f = forecast(s, t, horizon, thr, cap, analogs, inflate)
                    if all(m in f for m in rec):
                        for m in rec:
                            rec[m].append(f[m])
                        ys.append(float(fut.min() <= thr))
                t += step
    y = np.array(ys)
    if calibrator is not None:
        rec["analog_calibrated"] = list(calibrator(np.array(rec["analog"])))
    if return_raw:
        return {"p": np.array(rec["analog"]), "y": y}
    res = {"cases": int(len(y)), "events": int(y.sum()), "base_rate": float(y.mean()) if len(y) else None}
    clim_brier = brier(np.full_like(y, y.mean()), y)
    for m, p in rec.items():
        p = np.array(p)
        warn = p >= 0.5
        res[m] = {
            "brier": round(brier(p, y), 4),
            "brier_skill_vs_base_rate": round(1 - brier(p, y) / clim_brier, 3),
            "hit_rate": round(float(warn[y == 1].mean()), 3),
            "false_alarm_ratio": round(float((warn & (y == 0)).sum() / max(1, warn.sum())), 3),
            "warnings": int(warn.sum()),
        }
    # reliability of the (calibrated, if available) analog probabilities
    p = np.array(rec.get("analog_calibrated", rec["analog"]))
    bins = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01]
    rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (p >= lo) & (p < hi)
        if k.sum():
            rel.append({"p": f"{lo:.1f}-{min(hi, 1):.1f}", "n": int(k.sum()), "mean_forecast": round(float(p[k].mean()), 3),
                        "observed": round(float(y[k].mean()), 3)})
    res["analog_reliability"] = rel
    return res


def first_warning(s: Series, crossing: int, thr: float, cap: float, horizon: int, method: str,
                  inflate: float, start: int, first_analog_year: int = 1986, p_warn: float = 0.5) -> int | None:
    """Earliest day from which `method` warned every day until the crossing (days of lead)."""
    year = dt.date.fromordinal(crossing).year
    years = list(range(first_analog_year, year))
    lead = None
    for t in range(start, crossing):
        f = forecast(s, t, horizon, thr, cap, years, inflate)
        ok = f.get(method, 0) >= p_warn
        if ok and lead is None:
            lead = crossing - t
        elif not ok:
            lead = None
    return lead


def fit_calibrator(p: np.ndarray, y: np.ndarray):
    """Isotonic map from raw ensemble share to observed frequency, fitted on calibration years only."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    return iso.predict
