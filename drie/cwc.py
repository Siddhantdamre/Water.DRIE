"""Parse CWC weekly 'Live storage status of important reservoirs' bulletins (PDF) into rows.

Each bulletin has a table, one line per reservoir:
  no  NAME  FRL(m)  level(m)  live capacity at FRL (BCM)  live storage (BCM)  date  %cap  %last-year  %10-yr-avg ...
Lines are read from the PDF's text layer with pypdf. Rows that do not match the pattern are skipped
and counted, so a parse problem shows up as a low row count rather than silently.
"""
from __future__ import annotations

import re
from pathlib import Path

NUM = r"(-?\d+(?:\.\d+)?|-)"
ROW = re.compile(
    rf"^\s*[*$†#@]*\s*(\d{{1,3}})\s+(.+?)\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s+(\d\d-\d\d-\d{{2,4}})\s+{NUM}\s+{NUM}\s+{NUM}"
)


def _f(x: str) -> float | None:
    return None if x == "-" else float(x)


def parse_text(text: str) -> list[dict]:
    rows, seen = [], set()
    for line in text.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        no, name, frl, lvl, cap, live, date, pct, pct_ly, pct_avg = m.groups()
        no = int(no)
        if no in seen or not 1 <= no <= 200:
            continue
        seen.add(no)
        cap_v, live_v = _f(cap), _f(live)
        if cap_v is None or cap_v <= 0:
            continue
        rows.append({"no": no, "name": re.sub(r"\s+", " ", name).strip().upper(), "frl_m": _f(frl), "level_m": _f(lvl),
                     "capacity_bcm": cap_v, "live_bcm": live_v, "obs_date": date,
                     "pct_capacity": _f(pct), "pct_last_year": _f(pct_ly), "pct_10yr_avg": _f(pct_avg)})
    return rows


def parse_pdf(path: str | Path) -> list[dict]:
    import pypdf  # only needed for parsing
    reader = pypdf.PdfReader(str(path))
    return parse_text("\n".join(p.extract_text() or "" for p in reader.pages))
