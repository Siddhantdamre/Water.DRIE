"""The held-out study: every forecast method and every savings plan, scored on the same cases.

A case is one reservoir on one weekly issue date, above the line that day. Weekly cases overlap, so
uncertainty is taken by resampling whole calendar years (droughts hit many reservoirs at once).
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from .plan import required_saving
from .reservoir import CAPACITY_AF, Series, _same_day, analog_paths

FIRST = 1986
METHODS = ("analog", "average_change", "trend", "seasonal_odds")


def widen(paths: np.ndarray, factor: float, cap: float) -> np.ndarray:
    m = paths.mean(axis=0)
    return np.clip(m + factor * (paths - m), 0, cap)


def collect(series: dict[str, Series], frac: float, horizon: int, years: range, factor: float, step: int = 7,
            snow: dict | None = None) -> dict:
    """Forecasts, outcome, ML features and savings plans for every case."""
    rows, members, with_snow, need = [], [], [], []
    codes = list(series)
    for code, s in series.items():
        cap = CAPACITY_AF[code]
        line = frac * cap
        for year in years:
            analogs = list(range(FIRST, year))
            for t in range(dt.date(year, 1, 1).toordinal(), dt.date(year + 1, 1, 1).toordinal(), step):
                now, fut = s.live_at(t), s.window(t + 1, horizon)
                past = s.live_window(t - 29, 30)
                if not (np.isfinite(now) and now > line) or np.isnan(fut).any() or np.isnan(past).any():
                    continue
                raw = analog_paths(s, t, horizon, analogs)
                if len(raw) < 8:
                    continue
                paths = widen(raw, factor, cap)
                basin = (snow or {}).get(code)
                known = basin.at(t, []) if basin else None
                snowy = widen(analog_paths(s, t, horizon, analogs, basin), factor, cap) if known else paths
                mean = np.clip(raw.mean(axis=0), 0, cap)
                slope = np.polyfit(np.arange(30), past, 1)[0]
                tr = now + slope * np.arange(1, horizon + 1)
                # how often did this reservoir cross in this season, in earlier years that began above the line?
                ref, k, n = dt.date.fromordinal(t), 0, 0
                for y in analogs:
                    w = s.window(_same_day(y, ref), horizon + 1)
                    if not np.isnan(w).any() and w[0] > line:
                        n += 1
                        k += w[1:].min() <= line
                doy = 2 * np.pi * ref.timetuple().tm_yday / 365.25
                rows.append([codes.index(code), t, year, float(fut.min() <= line),
                             float((paths.min(axis=1) <= line).mean()), float(mean.min() <= line),
                             float(tr.min() <= line), (k + 0.5) / (n + 1),
                             now / cap, slope * horizon / cap, np.sin(doy), np.cos(doy), float((snowy.min(axis=1) <= line).mean()),
                             known[0] if known else np.nan])
                members.append(required_saving(paths, line) / cap)
                with_snow.append(required_saving(snowy, line) / cap)
                need.append([required_saving(fut, line)[0] / cap, required_saving(mean, line)[0] / cap,
                             required_saving(tr, line)[0] / cap])
    a = np.array(rows)
    return {"code": a[:, 0].astype(int), "t": a[:, 1].astype(int), "year": a[:, 2].astype(int), "y": a[:, 3],
            "p": {**dict(zip(METHODS, a[:, 4:8].T)), "snow_analog": a[:, 12]}, "snow": a[:, 13],
            "X": np.column_stack([a[:, 8:12], np.nan_to_num(a[:, 13], nan=1.0), np.isfinite(a[:, 13]), np.eye(len(codes))[a[:, 0].astype(int)]]),
            "members": members, "members_snow": with_snow, "need": np.array(need)}


def add_trained(cal: dict, test: dict) -> None:
    """Models fitted on the calibration years only: the isotonic map and two ordinary ML baselines."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    test["iso"] = {}
    for raw, name in (("snow_analog", "water_drie"), ("analog", "water_drie_no_snow")):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(cal["p"][raw], cal["y"])
        test["p"][name] = iso.predict(test["p"][raw])
        test["iso"][name] = [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()]
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(cal["X"], cal["y"])
    test["p"]["logistic"] = lr.predict_proba(test["X"])[:, 1]
    gb = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, early_stopping=False,
                                        random_state=0).fit(cal["X"], cal["y"])
    test["p"]["boosted_trees"] = gb.predict_proba(test["X"])[:, 1]


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def crossings(series: dict[str, Series], frac: float, years: range, quiet: int = 60) -> list[tuple[str, int]]:
    """Distinct crossings: first day at or below the line after at least `quiet` days above it."""
    out = []
    for code, s in series.items():
        above = 0
        for i, v in enumerate(s.x):
            if np.isnan(v):
                continue
            if v > frac * CAPACITY_AF[code]:
                above += 1
            else:
                if above >= quiet and dt.date.fromordinal(s.d0 + i).year in years:
                    out.append((code, s.d0 + i))
                above = 0
    return out


def bootstrap_years(test: dict, better: str, worse: str, n: int = 2000, seed: int = 0,
                    only: np.ndarray | None = None) -> list[float]:
    """95% interval for Brier(worse) - Brier(better), resampling whole years. Above 0 = `better` wins."""
    rng = np.random.default_rng(seed)
    d = (test["p"][worse] - test["y"]) ** 2 - (test["p"][better] - test["y"]) ** 2
    yr = test["year"]
    if only is not None:
        d, yr = d[only], yr[only]
    ys = np.unique(yr)
    sums = np.array([d[yr == y].sum() for y in ys])
    cnt = np.array([(yr == y).sum() for y in ys])
    pick = rng.integers(0, len(ys), (n, len(ys)))
    return [round(float(q), 5) for q in np.quantile(sums[pick].sum(1) / cnt[pick].sum(1), [0.025, 0.975])]


def _watch(d: dict, watch: float) -> np.ndarray:
    """Cases with a real decision: the raw ensemble gives at least a `watch` chance of crossing."""
    return np.where(d["p"]["analog"] >= watch)[0]


def _plans(d: dict, idx: np.ndarray, q: float, which: str = "members") -> np.ndarray:
    return np.array([np.quantile(d[which][i], q, method="higher") for i in idx])


def plan_level(cal: dict, risk: float, watch: float = 0.1) -> float:
    """Lowest ensemble quantile whose plan kept at least 1 - risk of the calibration cases above the line."""
    idx = _watch(cal, watch)
    for q in np.round(np.arange(0.5, 1.0001, 0.01), 2):
        if np.mean(_plans(cal, idx, q) >= cal["need"][idx, 0]) >= 1 - risk:
            return float(q)
    return 1.0


def margin(cal: dict, column: int, risk: float, watch: float = 0.1) -> float:
    """Flat extra saving (share of capacity per day) that makes a one-path plan hold 1 - risk of the time."""
    n = cal["need"][_watch(cal, watch)]
    return float(max(0.0, np.quantile(n[:, 0] - n[:, column], 1 - risk, method="higher")))


def plan_backtest(cal: dict, test: dict, risk: float, watch: float = 0.1) -> dict:
    """Would each plan, followed from the issue date, have kept the ACTUAL path above the line?"""
    idx = _watch(test, watch)
    need = test["need"][idx]
    q = plan_level(cal, risk, watch)
    plans = {"ensemble_with_snow": _plans(test, idx, 1 - risk, "members_snow"), "ensemble_no_snow": _plans(test, idx, 1 - risk),
             "ensemble_no_snow_tuned": _plans(test, idx, q),
             "average_path": need[:, 1], "trend_path": need[:, 2],
             "average_path_plus_margin": need[:, 1] + margin(cal, 1, risk, watch),
             "trend_path_plus_margin": need[:, 2] + margin(cal, 2, risk, watch)}
    crossed = need[:, 0] > 0
    return {"promised": 1 - risk, "cases": int(len(idx)), "would_have_crossed": int(crossed.sum()), "ensemble_quantile": q,
            "plans": {k: {"held": round(float((c >= need[:, 0]).mean()), 3),
                          "rescued": round(float((c >= need[:, 0])[crossed].mean()), 3),
                          "water_vs_hindsight": round(float(c.mean() / need[:, 0].mean()), 2)} for k, c in plans.items()}}
