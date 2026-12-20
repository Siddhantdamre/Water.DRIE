"""Real-data results: writes docs/results_reservoir.json.

  python -m drie.fetch          # once: downloads CDEC + CWC data into data/
  python bench_reservoir.py     # a few minutes
"""
import datetime as dt
import json

from drie.india import load, run
from drie.reservoir import CAPACITY_AF, NAMES, Series, evaluate, first_warning, fit_calibrator, load_cdec

THR_FRAC, INFLATE_GRID = 0.30, (0.5, 0.75, 1.0)
CAL_YEARS, TEST_YEARS = range(1996, 2010), range(2010, 2027)


def main() -> None:
    S = {c: Series(*load_cdec(f"data/cdec/{c}.csv"), CAPACITY_AF[c]) for c in CAPACITY_AF}
    # spread factor chosen on calibration years (90-day horizon)
    cal_brier = {inf: evaluate(S, THR_FRAC, 90, CAL_YEARS, inf)["analog"]["brier"] for inf in INFLATE_GRID}
    inflate = min(cal_brier, key=cal_brier.get)
    california = {}
    for h in (30, 60, 90):
        raw = evaluate(S, THR_FRAC, h, CAL_YEARS, inflate, return_raw=True)
        california[f"{h}d"] = evaluate(S, THR_FRAC, h, TEST_YEARS, inflate, calibrator=fit_calibrator(raw["p"], raw["y"]))

    e = Series(*load_cdec("data/cdec/ORO_elev.csv"))
    shut = dt.date(2021, 8, 5).toordinal()
    thr = e.at(shut)
    oroville = {"event": "Hyatt Powerplant taken offline for low lake level, 2021-08-05 (first time ever)",
                "threshold_ft": thr, "warning_lead_days": {}}
    for m in ("analog", "climatology", "trend"):
        for h in (90, 180):
            lead = first_warning(e, shut, thr, 1e9, h, m, inflate, dt.date(2020, 10, 1).toordinal())
            oroville["warning_lead_days"][f"{m}_{h}d"] = {"days": lead, "from": str(dt.date.fromordinal(shut - lead)) if lead else None}

    b = load("data/cwc2024/parsed.json")
    india = {"issued_2024-03-28": run(b),
             "issued_2024-03-07": run(b, issue="2024-03-07", target="2024-05-09", cal_issue="2024-01-04", cal_target="2024-03-07")}

    out = {"california": {"reservoirs": NAMES, "threshold": f"{int(THR_FRAC * 100)}% of capacity",
                          "calibration_years": f"{CAL_YEARS.start}-{CAL_YEARS.stop - 1}", "test_years": f"{TEST_YEARS.start}-{TEST_YEARS.stop - 1}",
                          "spread_factor": inflate, "spread_factor_calibration_brier": cal_brier, "results": california},
           "oroville_2021": oroville, "india_2024": india}
    with open("docs/results_reservoir.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps({k: {m: v[m] for m in ("analog", "analog_calibrated", "climatology", "trend")} for k, v in california.items()}, indent=1))
    print(json.dumps(oroville, indent=1))
    for k, v in india.items():
        print(k, {m: v[m] for m in ("cwc_flag", "trend", "normal", "water_drie")})


if __name__ == "__main__":
    main()
