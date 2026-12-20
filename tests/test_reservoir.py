"""Real-data modules, tested on small synthetic inputs (no downloads)."""
import datetime as dt

import numpy as np

from drie.cwc import parse_text
from drie.india import run
from drie.reservoir import Series, despike, forecast


def _seasonal(years=20, dry_year=None, cap=1000.0):
    d0 = dt.date(1990, 1, 1).toordinal()
    n = dt.date(1990 + years, 1, 1).toordinal() - d0
    t = np.arange(n)
    x = 0.6 * cap + 0.25 * cap * np.cos(2 * np.pi * (t - 60) / 365.25)   # fills in winter, drains by autumn
    if dry_year is not None:
        a = dt.date(dry_year, 1, 1).toordinal() - d0
        x[a:] -= 0.3 * cap                                                # a drought year starts low
    return d0, x, cap


def test_analog_forecast_flags_a_reservoir_that_starts_the_dry_season_low():
    d0, x, cap = _seasonal(dry_year=2008)
    s = Series(d0, x)
    years = list(range(1990, 2008))
    t = dt.date(2008, 5, 1).toordinal()
    f = forecast(s, t, 120, 0.30 * cap, cap, years)
    assert f["analog"] > 0.9
    t_ok = dt.date(2006, 5, 1).toordinal()
    assert forecast(s, t_ok, 120, 0.30 * cap, cap, list(range(1990, 2006)))["analog"] < 0.1


def test_forecast_uses_only_the_analog_years_given():
    d0, x, cap = _seasonal()
    s = Series(d0, x)
    t = dt.date(2005, 5, 1).toordinal()
    assert "analog" not in forecast(s, t, 60, 0.3 * cap, cap, [2001, 2002])   # too few analogs: no forecast


def test_despike_removes_a_one_day_logger_glitch_but_keeps_a_real_decline():
    x = np.linspace(800, 300, 200)
    x[100] = 0.0
    y = despike(x, cap=1000)
    assert abs(y[100] - x[99]) < 10
    assert y[-1] == x[-1]


SAMPLE = """1 GOBIND SAGAR(BHAKRA) 512.06 479.73 6.229 1.654 28-03-2024 27 29 29 676 1379
*2 PONG DAM(BEAS) 423.67 401.78 6.157 1.592 22-05-24 26 36 27 0 396
43 KRISHNARAJA SAGARA 752.5 739.39 1.163 0.091 24-05-24 8 8 18 93 43
not a table line 12 34
"""


def test_cwc_parser_reads_both_date_formats_and_skips_other_lines():
    rows = parse_text(SAMPLE)
    assert [r["no"] for r in rows] == [1, 2, 43]
    assert rows[0]["capacity_bcm"] == 6.229 and rows[0]["live_bcm"] == 1.654
    assert rows[2]["name"] == "KRISHNARAJA SAGARA" and rows[2]["pct_10yr_avg"] == 18


def _bulletins():
    dates = ["2024-01-04", "2024-01-11", "2024-01-18", "2024-01-25", "2024-02-01", "2024-02-08", "2024-02-15",
             "2024-02-22", "2024-02-29", "2024-03-07", "2024-03-14", "2024-03-21", "2024-03-28", "2024-04-04",
             "2024-04-11", "2024-04-18", "2024-04-25", "2024-05-02", "2024-05-09", "2024-05-16", "2024-05-23", "2024-05-30"]
    rng = np.random.default_rng(0)
    b = {d: {} for d in dates}
    for k in range(60):
        start = rng.uniform(15, 70)
        rate = rng.uniform(0.2, 1.2)          # percentage points per week
        for w, d in enumerate(dates):
            p = max(0.0, start - rate * w)
            b[d][f"R{k}"] = {"live_bcm": p / 100, "capacity_bcm": 1.0, "pct_10yr_avg": max(1.0, 50 - 0.7 * w)}
    return b


def test_india_case_runs_and_scores_every_method():
    r = run(_bulletins())
    for m in ("cwc_flag", "trend", "normal", "water_drie"):
        assert 0 <= r[m]["brier"] <= 1
    assert r["calibration"]["point_forecast_used"] in ("trend", "normal")
    assert r["reservoirs"] > 0
