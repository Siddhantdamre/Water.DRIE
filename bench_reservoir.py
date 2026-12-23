"""Real-data results: writes docs/results_reservoir.json and docs/planner_data.js.

  python -m drie.fetch          # once: downloads CDEC, snow and CWC data into data/
  python bench_reservoir.py     # under 2 minutes, one process per horizon
"""
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drie.accounting import ledger, value
from drie.india import load, run
from drie.plan import price_of_waiting, required_saving
from drie.reservoir import CAPACITY_AF, NAMES, Series, analog_paths, first_warning, load_cdec
from drie.snow import Snow, courses
from drie.study import add_trained, bootstrap_years, brier, collect, crossings, plan_backtest, widen

FRAC, FACTORS, HORIZONS = 0.30, (0.5, 0.75, 1.0), (30, 60, 90, 180)
CAL, TEST = range(1996, 2010), range(2010, 2027)
YES_NO = ("average_change", "trend")          # these answer yes or no; the rest give probabilities


def scores(p, y) -> dict:
    warn, base = p >= 0.5, float(np.mean((y.mean() - y) ** 2))
    hit = int((warn & (y == 1)).sum())
    return {"brier": round(brier(p, y), 4), "skill": round(1 - brier(p, y) / base, 3), "caught": round(hit / y.sum(), 3),
            "false_share": round(1 - hit / int(warn.sum()), 3) if warn.any() else None, "warnings": int(warn.sum())}


def reliability(p, y) -> list[dict]:
    out = []
    for a, b in zip((0, .1, .3, .5, .7, .9), (.1, .3, .5, .7, .9, 1.01)):
        m = (p >= a) & (p < b)
        if m.any():
            out.append({"bin": f"{a}-{min(b, 1)}", "n": int(m.sum()), "forecast": round(float(p[m].mean()), 3), "observed": round(float(y[m].mean()), 3)})
    return out


def load_all() -> tuple[dict, dict]:
    return ({c: Series(*load_cdec(f"data/cdec/{c}.csv"), CAPACITY_AF[c]) for c in CAPACITY_AF},
            {c: Snow.load(f"data/snow/{c}.csv") for c in courses()})


def spread_brier(factor: float) -> float:
    d = collect(load_all()[0], FRAC, 90, CAL, factor)
    return brier(d["p"]["analog"], d["y"])


def one_horizon(h: int, factor: float) -> tuple[dict, dict]:
    S, snow = load_all()
    cal, test = collect(S, FRAC, h, CAL, factor, snow=snow), collect(S, FRAC, h, TEST, factor, snow=snow)
    add_trained(cal, test)
    y, seen = test["y"], np.isfinite(test["snow"])
    spring = {m: scores(test["p"][m][seen], y[seen]) for m in ("water_drie", "water_drie_no_snow", "boosted_trees")}
    return {
        "cases": len(y), "cases_that_crossed": int(y.sum()), "methods": {m: scores(p, y) for m, p in test["p"].items()},
        "reliability": {m: reliability(test["p"][m], y) for m in ("snow_analog", "water_drie")},
        "brier_gain_95_interval": {m: bootstrap_years(test, "water_drie", m) for m in test["p"] if m != "water_drie"},
        "when_a_survey_is_known": {"cases": int(seen.sum()), "cases_that_crossed": int(y[seen].sum()), "methods": spring,
                                   "gain_over_no_snow_95_interval": bootstrap_years(test, "water_drie", "water_drie_no_snow", only=seen),
                                   "gain_over_boosted_trees_95_interval": bootstrap_years(test, "water_drie", "boosted_trees", only=seen)},
        "gain_over_no_snow_by_year": {int(q): round(float(np.sum(((test["p"]["water_drie_no_snow"] - y) ** 2 - (test["p"]["water_drie"] - y) ** 2)[test["year"] == q])), 2)
                                      for q in np.unique(test["year"])},
        "value_by_cost_loss_ratio": {str(r): {m: round(value(p, y, r, 0.5 if m in YES_NO else None), 2) for m, p in test["p"].items()}
                                     for r in (0.05, 0.1, 0.2, 0.5)},
        "savings_plans": {f"{int(100 - 100 * r)}%": plan_backtest(cal, test, r) for r in (0.1, 0.2)}}, test["iso"]


def oroville(s: Series, factor: float, snow: Snow) -> dict:
    """What the planner would have said in 2021, against what the lake then did."""
    cap, shut = CAPACITY_AF["ORO"], dt.date(2021, 8, 5).toordinal()
    line, end, plans = s.at(shut), dt.date(2021, 10, 31), []
    for d in (dt.date(2021, 4, 28), dt.date(2021, 6, 4), dt.date(2021, 7, 1)):
        t = d.toordinal()
        h = (end - d).days
        said = {}
        for name, sn in (("with_snow", snow), ("no_snow", None)):
            paths = widen(analog_paths(s, t, h, list(range(1986, 2021)), sn), factor, cap)
            said[name] = {"chance": round(float((paths.min(axis=1) <= line).mean()), 3), "plan_90_percent": [
                {k: (None if v == float("inf") else round(v)) for k, v in w.items()} for w in price_of_waiting(paths, line, 0.1, [0, 14, 30])]}
        plans.append({"asked_on": str(d), "days": h, "needed_in_hindsight_per_day": round(float(required_saving(s.window(t + 1, h), line)[0])),
                      "snow_share_of_normal": round(snow.at(t, [])[0], 2), **said})
    return {"line_af": line, "until": str(end), "plans": plans, "ledger": ledger(s, dt.date(2021, 1, 1), 12)}


def pack(s: Series) -> dict:
    """Daily differences in units of 100 acre-feet, for the browser planner."""
    first = int(np.argmax(np.isfinite(s.x)))
    delta, last = [], 0
    for v in s.x[first:]:
        if np.isnan(v):
            delta.append(None)
        else:
            q = round(v / 100)
            delta.append(q - last)
            last = q
    return {"start": str(dt.date.fromordinal(s.d0 + first)), "delta": delta}


def main() -> None:
    S, snow = load_all()
    with ProcessPoolExecutor(4) as pool:
        spread = dict(zip(FACTORS, pool.map(spread_brier, FACTORS)))
        factor = min(spread, key=spread.get)
        done = dict(zip(HORIZONS, pool.map(one_horizon, HORIZONS, [factor] * len(HORIZONS))))
    results = {f"{h}d": r for h, (r, _) in done.items()}
    maps = {k: {h: m[name] for h, (_, m) in done.items()} for k, name in (("snow", "water_drie"), ("plain", "water_drie_no_snow"))}

    e = Series(*load_cdec("data/cdec/ORO_elev.csv"))
    shut = dt.date(2021, 8, 5).toordinal()
    lead = {f"{m}_{h}d": first_warning(e, shut, e.at(shut), 1e9, h, m, factor, dt.date(2020, 10, 1).toordinal())
            for m in ("analog", "climatology", "trend") for h in (90, 180)}
    lead |= {f"analog_with_snow_{h}d": first_warning(e, shut, e.at(shut), 1e9, h, "analog", factor, dt.date(2020, 10, 1).toordinal(), snow=snow["ORO"])
             for h in (90, 180)}

    b = load("data/cwc2024/parsed.json")
    out = {"california": {"reservoirs": NAMES, "line": "30% of capacity", "calibration_years": "1996-2009", "test_years": "2010-2026",
                          "distinct_crossings_in_test_years": len(crossings(S, FRAC, TEST)), "spread_factor": factor,
                          "spread_factor_brier": spread, "results": results},
           "oroville_2021": {"event": "Hyatt Powerplant taken offline for low lake level, 2021-08-05", "elevation_ft": e.at(shut),
                             "warning_lead_days": lead, "planner": oroville(S["ORO"], factor, snow["ORO"])},
           "india_2024": {"issued_2024-03-28": run(b), "issued_2024-03-07": run(b, "2024-03-07", "2024-05-09", "2024-01-04", "2024-03-07")}}
    with open("docs/results_reservoir.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    data = {"factor": factor, "first_year": 1986, "calibration": maps,
            "reservoirs": {c: {"name": NAMES[c], "capacity": CAPACITY_AF[c], **pack(S[c]),
                               "snow": snow[c].pack() if c in snow else None} for c in S}}
    with open("docs/planner_data.js", "w") as f:
        f.write("// Daily storage and monthly snow surveys, California Data Exchange Center (CDEC), Department of Water Resources. Built by bench_reservoir.py.\n"
                "window.DRIE_DATA=" + json.dumps(data, separators=(",", ":")) + ";\n")
    for h, r in results.items():
        print(h, r["cases"], r["cases_that_crossed"], json.dumps(r["methods"]))
    print(json.dumps(out["oroville_2021"]["warning_lead_days"]), out["california"]["distinct_crossings_in_test_years"])
    print(json.dumps(out["oroville_2021"]["planner"]["plans"]))


if __name__ == "__main__":
    main()
