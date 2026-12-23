"""Planner, accounting and the browser engine, on small synthetic inputs (no downloads)."""
import datetime as dt
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from drie.accounting import cheapest_plan, ledger, value
from drie.plan import price_of_waiting, required_saving, saving_for_risk
from drie.reservoir import Series, analog_paths, causal
from drie.snow import RELEASE, Snow, adjust
from drie.study import widen

ROOT = Path(__file__).resolve().parents[1]
CAP = 1000.0


def lake(years=20, seed=1):
    d0 = dt.date(1990, 1, 1).toordinal()
    n = dt.date(1990 + years, 1, 1).toordinal() - d0
    t, rng = np.arange(n), np.random.default_rng(seed)
    x = 550 + 230 * np.cos(2 * np.pi * (t - 60) / 365.25) + np.interp(t, np.arange(0, n + 200, 200), rng.normal(0, 60, n // 200 + 2)[: len(np.arange(0, n + 200, 200))])
    return Series(d0, np.round(x, 1))


def test_required_saving_is_exactly_enough_and_no_more():
    paths = np.random.default_rng(0).normal(0, 4, (200, 60)).cumsum(axis=1) + 60 - np.arange(60)
    for delay in (0, 10):
        c = required_saving(paths, 30.0, delay)
        ramp = np.maximum(0, np.arange(1, 61) - delay)
        ok = np.isfinite(c)
        assert ((paths[ok] + c[ok, None] * ramp).min(axis=1) >= 30 - 1e-9).all()
        tight = ok & (c > 0)
        assert ((paths[tight] + (c[tight, None] - 1e-6) * ramp).min(axis=1) < 30).all()
        assert ((paths[~ok][:, :delay] < 30).any(axis=1)).all()


def test_saving_for_risk_leaves_at_most_that_share_unprotected():
    c = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, math.inf])
    assert saving_for_risk(c, 0.1) == 7 and saving_for_risk(c, 0.2) == 6
    assert saving_for_risk(c, 0.05) == math.inf


def test_waiting_never_makes_the_daily_saving_smaller():
    s = lake()
    t = dt.date(2008, 5, 1).toordinal()
    w = price_of_waiting(analog_paths(s, t, 150, list(range(1990, 2008))), 0.4 * CAP, 0.1, [0, 14, 30, 60])
    assert all(a["per_day"] <= b["per_day"] for a, b in zip(w, w[1:]))


def test_ledger_balances_and_refuses_missing_days():
    s = lake()
    rows = ledger(s, dt.date(2007, 1, 1), 12)
    for r in rows:
        assert abs(r["opening"] + r["gains"] - r["draws"] - r["closing"]) < 1e-6
    assert all(a["closing"] == b["opening"] for a, b in zip(rows, rows[1:]))
    s.x[dt.date(2007, 3, 9).toordinal() - s.d0] = np.nan
    with pytest.raises(ValueError):
        ledger(s, dt.date(2007, 1, 1), 12)


def test_value_is_one_for_a_perfect_forecast_and_zero_for_the_base_rate():
    y = np.array([0, 0, 0, 1.0])
    assert value(y, y, 0.2) == pytest.approx(1)
    assert value(np.full(4, y.mean()), y, 0.2) == pytest.approx(0)


def test_cheapest_plan_beats_every_other_saving():
    c = np.array([0, 0, 2, 3, 5, 9, math.inf])
    best = cheapest_plan(c, 30, 1.0, 500.0)
    for s in np.linspace(0, 12, 400):
        assert best["total"] <= s * 30 + np.mean(c > s) * 500 + 1e-9


def test_live_values_never_depend_on_later_readings():
    x = lake().x.copy()
    x[500] = 0.0
    full = causal(x, CAP)
    for cut in (499, 500, 501, 502, 3000):
        np.testing.assert_array_equal(full[: cut + 1], causal(x[: cut + 1], CAP))
    assert full[500] == x[499]


def snowpack(seed=3, last=2008):
    """Six courses, 1990 on; some surveys missed, some late."""
    rng, water = np.random.default_rng(seed), {}
    for y in range(1990, last + 1):
        wet = rng.uniform(0.2, 2)
        for m in (2, 3, 4, 5):
            for c in range(6):
                if rng.random() > 0.15:
                    seen = dt.date(y, m, 1).toordinal() + int(rng.integers(-4, 9))
                    water.setdefault(y, {}).setdefault(m, {})[f"C{c}"] = (round(20 * wet * (1 + c / 5), 1), seen + RELEASE)
    return Snow(water)


def test_snow_never_uses_a_survey_before_it_is_known_or_a_later_year():
    s, years = snowpack(), list(range(1990, 2008))
    for day in range(dt.date(2008, 1, 1).toordinal(), dt.date(2008, 9, 30).toordinal(), 5):
        cut = {y: {m: {c: v for c, v in got.items() if y < 2008 or v[1] <= day} for m, got in ms.items()} for y, ms in s.water.items()}
        a, b = s.at(day, years), Snow(cut).at(day, years)
        assert (a is None) == (b is None)
        if a:
            assert a[0] == b[0]
            np.testing.assert_array_equal(a[1], b[1])
    assert s.at(dt.date(2008, 2, 2).toordinal(), years) is None
    assert s.at(dt.date(2008, 11, 1).toordinal(), years) is None


def test_adjust_recovers_a_known_snow_effect():
    snow = np.linspace(0.2, 2, 15)
    paths = 500 + np.outer(snow, np.linspace(0, 100, 30))          # storage rises 100 per unit of snow by day 30
    out = adjust(paths, snow, 0.5, ridge=0)
    np.testing.assert_allclose(out, np.tile(500 + 0.5 * np.linspace(0, 100, 30), (15, 1)), atol=1e-6)
    np.testing.assert_allclose(adjust(paths, snow, 0.5, ridge=1e12), paths, atol=1e-6)


def test_a_missed_survey_does_not_look_like_a_dry_year():
    water = {y: {4: {f"C{c}": (10.0 * (c + 1), 0) for c in range(5)}} for y in range(1990, 2009)}
    del water[2008][4]["C4"]                                        # the snowiest course was not visited
    assert Snow(water).index(2008, 4, 2008) == pytest.approx(1)


NODE = r"""
const D = require(process.argv[1]), q = JSON.parse(require("fs").readFileSync(0, "utf8"));
const s = { d0: D.toDay(q.start), x: q.x }, day = D.toDay(q.date);
const e = D.ensemble(s, day, q.h, q.factor, q.cap, q.first, q.snow), need = D.requiredSaving(e.paths, q.line, 0);
const csv = D.parseCsv("date,storage\n2024-01-01,10\n2024-01-08,17\n2024-02-31,5\n");
console.log(JSON.stringify({ paths: e.paths, snow: e.snow, years: e.years, chance: D.chance(e.paths, q.line), need,
  waits: [0, 14, 30].map((d) => D.savingForRisk(D.requiredSaving(e.paths, q.line, d), 0.1)).map((v) => Number.isFinite(v) ? v : null),
  best: D.cheapestPlan(need, q.h, 1, 5000), ledger: D.ledger(s, 2007, 0, 12, q.first),
  cal: [0, 0.1, 0.35, 1].map((p) => D.calibrate([[0.1, 0.3, 0.5], [0.05, 0.2, 0.6]], p)), csv,
  unpack: D.unpack({ start: "2020-01-01", delta: [5, 2, null, -1] }) }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("use_snow", [False, True])
@pytest.mark.parametrize("date", ["2008-02-29", "2008-05-01"])
def test_browser_engine_gives_the_same_numbers_as_python(date, use_snow):
    s, snow = lake(), snowpack() if use_snow else None
    t, h, line, factor = dt.date.fromisoformat(date).toordinal(), 120, 0.42 * CAP, 0.75
    q = {"start": "1990-01-01", "x": s.x.tolist(), "date": date, "h": h, "line": line, "cap": CAP, "factor": factor, "first": 1990,
         "snow": snow.pack() if snow else None}
    run = subprocess.run(["node", "-e", NODE, str(ROOT / "docs" / "engine.js")], input=json.dumps(q), capture_output=True, text=True, check=True)
    js = json.loads(run.stdout)
    paths = widen(analog_paths(s, t, h, list(range(1990, 2008)), snow), factor, CAP)
    assert (js["snow"] is not None) == use_snow
    if snow:
        assert js["snow"]["index"] == pytest.approx(snow.at(t, [])[0])
    need = required_saving(paths, line)
    np.testing.assert_allclose(js["paths"], paths, atol=1e-8)
    assert js["chance"] == pytest.approx((paths.min(axis=1) <= line).mean())
    np.testing.assert_allclose(js["need"], need, atol=1e-8)
    py = [w["per_day"] if math.isfinite(w["per_day"]) else None for w in price_of_waiting(paths, line, 0.1, [0, 14, 30])]
    assert js["waits"] == pytest.approx(py)
    assert js["best"] == pytest.approx(cheapest_plan(need, h, 1, 5000))
    py_rows = [r for r in ledger(s, dt.date(2007, 1, 1), 12)]
    for a, b in zip(js["ledger"], py_rows, strict=True):
        assert a["month"] == b["month"]
        # Python's "usual" years start in 1986; this lake starts in 1990, so both see the same years
        for k in ("opening", "gains", "draws", "closing", "change", "usual_change", "versus_usual"):
            assert a[k] == pytest.approx(b[k], abs=1e-6)
    assert js["cal"] == pytest.approx(np.interp([0, 0.1, 0.35, 1], [0.1, 0.3, 0.5], [0.05, 0.2, 0.6]).tolist())
    assert js["csv"]["x"] == pytest.approx([10, 11, 12, 13, 14, 15, 16, 17]) and js["csv"]["skipped"] == 2
    assert js["unpack"]["x"] == [500, 700, None, 600]


def test_extra_inputs_use_complete_known_months_and_the_right_water_year():
    from bench_inputs import previous_water_year, since_october
    table = {(y, m): float(100 * (y - 1989) + m) for y in range(1989, 2009) for m in range(1, 13)}
    years = [2005, 2006, 2007]

    def expect(months):                                            # months as (year offset, month)
        tot = [sum(table[y + o, m] for o, m in months) for y in [2008, *years]]
        return tot[0] / np.mean(tot[1:])
    day = lambda *d: dt.date(*d).toordinal()  # noqa: E731
    assert since_october(table, day(2008, 3, 9), years)[0] == pytest.approx(expect([(-1, 10), (-1, 11), (-1, 12), (0, 1)]))
    assert since_october(table, day(2008, 3, 12), years)[0] == pytest.approx(expect([(-1, 10), (-1, 11), (-1, 12), (0, 1), (0, 2)]))
    assert since_october(table, day(2008, 1, 5), years)[0] == pytest.approx(expect([(-1, 10), (-1, 11)]))
    assert since_october(table, day(2008, 10, 20), years) is None
    assert since_october(table, day(2008, 11, 20), years)[0] == pytest.approx(expect([(0, 10)]))
    assert previous_water_year(table, day(2008, 4, 1), years)[0] == pytest.approx(
        expect([(-2, 10), (-2, 11), (-2, 12)] + [(-1, m) for m in range(1, 10)]))
