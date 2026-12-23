"""Would the other inputs that official forecasts use improve on snow? Writes docs/results_inputs.json.

Design years 1996-2009 only: the 2010-2026 test years are not touched. Inputs, all as a share of normal:
  snow       latest snow survey (drie/snow.py)
  runoff     natural river runoff since 1 October
  rain       precipitation since 1 October (Northern Sierra 8-, San Joaquin 5-, Tulare 6-station index)
  last_year  precipitation in the whole previous water year: dry soils soak up the next snowmelt

A month counts from 10 days after it ends. CDEC serves today's (possibly revised) figures, not the ones
first published, which can only flatter runoff and rain.

  python -m drie.fetch cdec snow inputs
  python bench_inputs.py        # about a minute, one process per horizon
"""
import collections
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from drie.reservoir import CAPACITY_AF, Series, _same_day, analog_paths, load_cdec
from drie.snow import Snow, courses
from drie.study import widen

RUNOFF = dict(SHA="SIS", ORO="FTO", CLE="TNL", NML="SNS", DNP="TLG", EXC="MRC", FOL="AMF", PNF="KGF", BUL="YRS", CMN="MKM", MIL="SJF")
RAIN = {**dict.fromkeys(("SHA", "ORO", "CLE", "FOL", "BUL"), "8SI"), **dict.fromkeys(("NML", "DNP", "EXC", "CMN", "MIL"), "5SI"), "PNF": "6SI"}
SETS = (("snow",), ("runoff",), ("rain",), ("last_year",), ("snow", "runoff"), ("snow", "rain"), ("snow", "last_year"),
        ("snow", "runoff", "rain"), ("snow", "rain", "last_year"))
RIDGE, SPREAD, HORIZONS, YEARS, FRAC = (1, 3, 10), (0.5, 0.75, 1.0), (30, 60, 90, 180), range(1996, 2010), 0.30


def monthly() -> dict:
    out = collections.defaultdict(dict)
    for name in ("runoff", "rain"):
        with open(f"data/inputs/{name}.csv") as f:
            for line in f.read().splitlines()[1:]:
                c = line.split(",")
                try:
                    out[c[0]][int(c[4][:4]), int(c[4][4:6])] = float(c[6])
                except ValueError:
                    pass
    return out


def share(total, year: int, years: list[int]):
    """(this year, each earlier year), as a share of the earlier years' average."""
    now, past = total(year), np.array([total(y) for y in years], float)
    if not np.isfinite(now) or not np.isfinite(past).any() or np.nanmean(past) <= 0:
        return None
    return now / np.nanmean(past), past / np.nanmean(past)


def since_october(table: dict, day: int, years: list[int]):
    ref, seen = dt.date.fromordinal(day), dt.date.fromordinal(day - 10)
    y, m = (seen.year, seen.month - 1) if seen.month > 1 else (seen.year - 1, 12)     # last complete month
    if ref.month >= 10 and m < 10:
        return None                                                                   # new water year, nothing known yet
    first = (y if m >= 10 else y - 1) - ref.year
    count = (m - 10) % 12 + 1

    def total(year):
        v = [table.get((year + first + (9 + k) // 12, (9 + k) % 12 + 1)) for k in range(count)]
        return np.nan if None in v else sum(v)
    return share(total, ref.year, years)


def previous_water_year(table: dict, day: int, years: list[int]):
    if dt.date.fromordinal(day).month >= 10:
        return None

    def total(year):
        v = [table.get((year - 2 if m >= 10 else year - 1, m)) for m in range(1, 13)]
        return np.nan if None in v else sum(v)
    return share(total, dt.date.fromordinal(day).year, years)


def shift(paths: np.ndarray, past: np.ndarray, now: np.ndarray, ridge: float):
    """drie.snow.adjust for several inputs at once."""
    ok = np.isfinite(past).all(axis=1)
    if ok.sum() < 8:
        return None
    p, x = paths[ok], past[ok]
    sd = x.std(axis=0) + 1e-9
    z = (x - x.mean(axis=0)) / sd
    beta = np.linalg.solve(z.T @ z + ridge * np.eye(z.shape[1]), z.T @ (p - p.mean(axis=0)))
    return p + ((now - x) / sd) @ beta


def one(h: int) -> dict:
    table, loss, crossed = monthly(), collections.defaultdict(list), []
    for code in CAPACITY_AF:
        s, cap = Series(*load_cdec(f"data/cdec/{code}.csv"), CAPACITY_AF[code]), CAPACITY_AF[code]
        snow = Snow.load(f"data/snow/{code}.csv") if code in courses() else None
        for year in YEARS:
            for t in range(dt.date(year, 1, 1).toordinal(), dt.date(year + 1, 1, 1).toordinal(), 7):
                now, fut, line = s.live_at(t), s.window(t + 1, h), FRAC * cap
                if not (np.isfinite(now) and now > line) or np.isnan(fut).any() or np.isnan(s.live_window(t - 29, 30)).any():
                    continue
                ref = dt.date.fromordinal(t)
                years = [y for y in range(1986, year) if not np.isnan(s.window(_same_day(y, ref), h + 1)).any()]
                raw = analog_paths(s, t, h, years)
                if len(raw) < 8:
                    continue
                y = float(fut.min() <= line)
                crossed.append(y)

                def miss(paths, spread):
                    return ((widen(paths, spread, cap).min(axis=1) <= line).mean() - y) ** 2
                plain = miss(raw, 0.75)
                loss["none"].append(plain)
                known = {} if snow is None else {
                    "snow": snow.at(t, years), "runoff": since_october(table[RUNOFF[code]], t, years),
                    "rain": since_october(table[RAIN[code]], t, years), "last_year": previous_water_year(table[RAIN[code]], t, years)}
                for names in SETS:
                    use = [known[n] for n in names if known.get(n) is not None]
                    for r in RIDGE:
                        moved = shift(raw, np.column_stack([u[1] for u in use]), np.array([u[0] for u in use]), r) if use else None
                        for f in SPREAD:
                            loss["+".join(names), r, f].append(plain if moved is None else miss(moved, f))
    base = np.mean(crossed) * (1 - np.mean(crossed))
    return {k: 1 - float(np.mean(v)) / base for k, v in loss.items()}


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        skill = list(pool.map(one, HORIZONS))
    best = {}
    for k in skill[0]:
        name, settings = (k, None) if k == "none" else (k[0], {"ridge": k[1], "spread": k[2]})
        mean = float(np.mean([d[k] for d in skill]))
        if name not in best or mean > best[name]["mean_skill"]:
            best[name] = {"mean_skill": mean, "by_horizon": {f"{h}d": round(d[k], 3) for h, d in zip(HORIZONS, skill)}, "settings": settings}
    best = dict(sorted(best.items(), key=lambda q: -q[1]["mean_skill"]))
    for v in best.values():
        v["mean_skill"] = round(v["mean_skill"], 4)
    with open("docs/results_inputs.json", "w") as f:
        json.dump({"years": "1996-2009 (design years only)", "score": "Brier skill against the base rate; best of 9 settings per input set", "input_sets": best}, f, indent=1)
    for k, v in best.items():
        print(k, v)


if __name__ == "__main__":
    main()
