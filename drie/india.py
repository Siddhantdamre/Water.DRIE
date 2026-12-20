"""India 2024: from the CWC bulletin of 28 March, which reservoirs will be near-dry by 30 May?

Source: Central Water Commission weekly bulletins "Live storage status of 150 important reservoirs",
January to June 2024 (cwc.gov.in), parsed by drie/cwc.py. Storage is live storage / live capacity.

Event: live storage at or below 5% of live capacity on the target date, for reservoirs above 5% on
the issue date (nine weeks earlier).

Forecasts made on the issue date, using only what was known then:
  cwc_flag   the bulletin's own way of reading the table: storage well below normal (under 60% of the
             10-year average for the date). Yes/no.
  trend      straight-line trend of the last 8 weekly readings, extended nine weeks. Yes/no.
  normal     today's storage scaled by the normal seasonal drawdown: x * avg(target date) / avg(today),
             where avg is the bulletin's 10-year average for each date (historical, known in advance).
  water.drie the better of trend/normal (chosen on an earlier window), turned into a probability with
             that window's errors: the same nine-week forecast made on 25 January for 28 March, across
             all 150 reservoirs, gives a distribution of misses; P(event) = share of those misses that
             would carry today's forecast to 5% or below (split-conformal style).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

THRESH = 5.0  # percent of live capacity


def load(path: str | Path) -> dict:
    """{date: {name: row}} from parsed.json written by drie.fetch."""
    raw = json.loads(Path(path).read_text())
    return {d: {r["name"]: r for r in rows} for d, rows in raw.items()}


def pct(row: dict) -> float:
    return 100.0 * (row["live_bcm"] or 0.0) / row["capacity_bcm"]


def _common(b: dict, dates: list[str]) -> list[str]:
    names = set(b[dates[0]])
    for d in dates[1:]:
        names &= set(b[d])
    return sorted(names)


def trend_forecast(b: dict, name: str, dates: list[str], issue: str, weeks: int) -> float:
    i = dates.index(issue)
    hist = dates[max(0, i - 7): i + 1]
    y = np.array([pct(b[d][name]) for d in hist])
    slope = np.polyfit(np.arange(len(y)), y, 1)[0] if len(y) >= 3 else 0.0
    return float(y[-1] + slope * weeks)


def normal_forecast(b: dict, name: str, issue: str, target: str) -> float:
    now = pct(b[issue][name])
    a0, a1 = b[issue][name]["pct_10yr_avg"], b[target][name]["pct_10yr_avg"]
    if not a0 or a1 is None:
        return now
    return float(now * a1 / a0)


def run(b: dict, issue: str = "2024-03-28", target: str = "2024-05-30",
        cal_issue: str = "2024-01-25", cal_target: str = "2024-03-28") -> dict:
    dates = sorted(b)
    weeks = round((np.datetime64(target) - np.datetime64(issue)).astype(int) / 7)
    names = _common(b, [cal_issue, cal_target, issue, target])

    # 1. calibration window: which point forecast misses less, and by how much
    errs = {"trend": [], "normal": []}
    for n in names:
        actual = pct(b[cal_target][n])
        errs["trend"].append(actual - trend_forecast(b, n, dates, cal_issue, weeks))
        errs["normal"].append(actual - normal_forecast(b, n, cal_issue, cal_target))
    mae = {k: float(np.mean(np.abs(v))) for k, v in errs.items()}
    best = min(mae, key=mae.get)
    resid = np.array(errs[best])

    # 2. forecasts on the issue date
    rows = []
    for n in names:
        now = pct(b[issue][n])
        if now <= THRESH:
            continue
        actual = pct(b[target][n])
        avg_now = b[issue][n]["pct_10yr_avg"]
        tr = trend_forecast(b, n, dates, issue, weeks)
        no = normal_forecast(b, n, issue, target)
        point = tr if best == "trend" else no
        p = float(np.mean(point + resid <= THRESH))
        rows.append({
            "name": n, "now_pct": round(now, 1), "actual_pct": round(actual, 1), "event": actual <= THRESH,
            "cwc_flag": bool(avg_now and now < 0.6 * avg_now), "trend": tr <= THRESH, "normal": no <= THRESH,
            "p_water_drie": round(p, 3),
        })
    y = np.array([r["event"] for r in rows], float)
    out = {"issue": issue, "target": target, "weeks": int(weeks), "reservoirs": len(rows), "events": int(y.sum()),
           "calibration": {"window": f"{cal_issue} -> {cal_target}", "mae_pct_points": {k: round(v, 2) for k, v in mae.items()},
                           "point_forecast_used": best}}
    for m in ("cwc_flag", "trend", "normal"):
        f = np.array([r[m] for r in rows], float)
        out[m] = _score(f, y)
    p = np.array([r["p_water_drie"] for r in rows])
    out["water_drie"] = _score(p, y)
    out["events_list"] = [{k: r[k] for k in ("name", "now_pct", "actual_pct", "p_water_drie", "cwc_flag", "trend", "normal")}
                          for r in rows if r["event"]]
    out["top_false_alarms"] = sorted(({k: r[k] for k in ("name", "now_pct", "actual_pct", "p_water_drie")}
                                      for r in rows if not r["event"] and r["p_water_drie"] >= 0.5),
                                     key=lambda r: -r["p_water_drie"])[:10]
    return out


def _score(f: np.ndarray, y: np.ndarray) -> dict:
    warn = f >= 0.5
    base = float(np.mean((y.mean() - y) ** 2))
    b = float(np.mean((f - y) ** 2))
    return {"brier": round(b, 4), "brier_skill_vs_base_rate": round(1 - b / base, 3) if base else None,
            "caught": int((warn & (y == 1)).sum()), "of": int(y.sum()), "warnings": int(warn.sum()),
            "false_warnings": int((warn & (y == 0)).sum())}
