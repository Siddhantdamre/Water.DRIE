"""Mountain snow: the water that has not reached the reservoir yet.

Source: California Cooperative Snow Surveys, manual snow courses measured around the 1st of February,
March, April and May (CDEC sensor 3, monthly). drie/snow_courses.txt lists the courses in the river
basin above each reservoir. San Luis is filled by pumps, so it has none.

Index: snow water at a basin's courses / the average of those same courses in earlier years. 1 = normal.
Both sums use the same courses, so a missed survey does not look like a dry year.

No peeking: a course counts from RELEASE days after its own measurement date, and "normal" uses only
years before the forecast year.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

RELEASE = 10                # days from measurement to use; the state's own bulletin follows within about this time
MONTHS = (2, 3, 4, 5)
LAST_USE = (9, 30)          # after September the next winter matters, not the last one
MIN_COURSES, MIN_YEARS = 3, 8


def courses(path: str | Path = Path(__file__).parent / "snow_courses.txt") -> dict[str, list[str]]:
    return {f[0]: f[1:] for f in (line.split() for line in Path(path).read_text().splitlines()) if f}


class Snow:
    """water[year][month] = {course: (inches, day known)} for one basin."""

    def __init__(self, water: dict):
        self.water = water
        self._cache = {}

    @classmethod
    def load(cls, path: str | Path) -> "Snow":
        water = {}
        for line in Path(path).read_text().splitlines()[1:]:
            f = line.split(",")
            try:
                v, y, m = float(f[6]), int(f[4][:4]), int(f[4][4:6])
            except (ValueError, IndexError):
                continue
            if v < 0 or m not in MONTHS:
                continue
            first = dt.date(y, m, 1)
            try:
                seen = dt.date(int(f[5][:4]), int(f[5][4:6]), int(f[5][6:8]))
            except ValueError:
                seen = first
            if abs((seen - first).days) > 20:       # a mistyped date: assume the end of the survey window
                seen = first + dt.timedelta(days=7)
            water.setdefault(y, {}).setdefault(m, {})[f[0]] = (v, seen.toordinal() + RELEASE)
        return cls(water)

    def _normal(self, before: int, month: int) -> dict:
        key = (before, month)
        if key not in self._cache:
            got = {}
            for y, months in self.water.items():
                if y < before:
                    for c, (v, _) in months.get(month, {}).items():
                        got.setdefault(c, []).append(v)
            self._cache[key] = {c: float(np.mean(v)) for c, v in got.items() if len(v) >= MIN_YEARS and np.mean(v) > 0}
        return self._cache[key]

    def index(self, year: int, month: int, before: int, known_by: int | None = None) -> float | None:
        """Snow in `year` as a share of normal, where normal = the average of years before `before`."""
        normal, have = self._normal(before, month), self.water.get(year, {}).get(month, {})
        use = [c for c in have if c in normal and (known_by is None or have[c][1] <= known_by)]
        if len(use) < MIN_COURSES:
            return None
        return sum(have[c][0] for c in use) / sum(normal[c] for c in use)

    def at(self, day: int, years: list[int]) -> tuple[float, np.ndarray] | None:
        """(index now, index in each of `years` at the same survey), from what was known on `day`."""
        d = dt.date.fromordinal(day)
        if (d.month, d.day) > LAST_USE:
            return None
        for m in reversed(MONTHS):
            now = self.index(d.year, m, d.year, day)
            if now is not None:
                past = [self.index(y, m, d.year) for y in years]
                return now, np.array([np.nan if v is None else v for v in past])
        return None

    def pack(self) -> dict:
        """For the browser: per course, inches x 10 and days from the 1st until known, year by year."""
        first, last = min(self.water), max(self.water)
        out = {}
        for y, months in self.water.items():
            for m, got in months.items():
                k = (y - first) * len(MONTHS) + MONTHS.index(m)
                for c, (v, day) in got.items():
                    a = out.setdefault(c, [[None] * ((last - first + 1) * len(MONTHS)) for _ in range(2)])
                    a[0][k], a[1][k] = round(v * 10), day - dt.date(y, m, 1).toordinal()
        return {"first": first, "last": last, "courses": out}


def adjust(paths: np.ndarray, past: np.ndarray, now: float, ridge: float) -> np.ndarray:
    """Move each earlier year's path to where it would be with this year's snow.

    For each day ahead, a straight line across the earlier years gives storage change per unit of snow;
    year y then shifts by slope * (snow now - snow in y). `ridge` pretend years with no snow effect hold
    the slope back when there is little evidence. Years without a survey are dropped.
    """
    ok = np.isfinite(past)
    if ok.sum() < 8:
        return paths
    p, s = paths[ok], past[ok]
    z = s - s.mean()
    slope = z @ (p - p.mean(axis=0)) / (z @ z + ridge * z.var() + 1e-12)
    return p + (now - s)[:, None] * slope
