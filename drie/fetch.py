"""Download the real data (not committed; data/ is gitignored).

  python -m drie.fetch cdec   # CDEC daily storage, 12 California reservoirs + Oroville elevation (~11 MB)
  python -m drie.fetch snow   # CDEC monthly snow surveys, 189 courses in 11 basins (~3 MB)
  python -m drie.fetch inputs # CDEC monthly natural runoff and rain indices, for bench_inputs.py (~0.4 MB)
  python -m drie.fetch cwc    # CWC weekly bulletins Jan-Jun 2024 (26 PDFs, ~78 MB) + parse (needs pypdf)

CDEC: California Data Exchange Center, Department of Water Resources (public data).
CWC: Central Water Commission, Government of India, "Live storage status of important reservoirs".
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

from .reservoir import CAPACITY_AF
from .snow import courses

ROOT = Path(__file__).resolve().parents[1]
CDEC = "https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet?Stations={s}&SensorNums={n}&dur_code=D&Start=1985-01-01&End=2026-12-01"
SNOW = "https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet?Stations={s}&SensorNums=3&dur_code=M&Start=1985-01-01&End=2026-12-01"
CWC = "https://cwc.gov.in/sites/default/files/{f}"


def _get(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 10_000:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    dest.write_bytes(urllib.request.urlopen(req, timeout=120).read())


def cdec() -> None:
    d = ROOT / "data" / "cdec"
    d.mkdir(parents=True, exist_ok=True)
    for s in CAPACITY_AF:
        _get(CDEC.format(s=s, n=15), d / f"{s}.csv")
    _get(CDEC.format(s="ORO", n=6), d / "ORO_elev.csv")


def snow() -> None:
    d = ROOT / "data" / "snow"
    d.mkdir(parents=True, exist_ok=True)
    for basin, stations in courses().items():
        _get(SNOW.format(s=",".join(stations)), d / f"{basin}.csv")


def inputs() -> None:
    d = ROOT / "data" / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    url = CDEC.replace("dur_code=D&Start=1985-01-01", "dur_code=M&Start=1984-10-01")
    _get(url.format(s="SIS,FTO,TNL,SNS,TLG,MRC,AMF,KGF,YRS,MKM,SJF", n=65), d / "runoff.csv")
    _get(url.format(s="8SI,5SI,6SI", n=2), d / "rain.csv")


def cwc() -> None:
    from .cwc import parse_pdf
    d = ROOT / "data" / "cwc2024"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for line in (Path(__file__).parent / "cwc_2024_urls.txt").read_text().split("\n"):
        if not line.strip():
            continue
        date, f = line.split()
        pdf = d / f"{date}.pdf"
        _get(CWC.format(f=f), pdf)
        out[date] = parse_pdf(pdf)
        if len(out[date]) < 140:
            raise SystemExit(f"{date}: parsed only {len(out[date])} reservoirs")
    (d / "parsed.json").write_text(json.dumps(out))


if __name__ == "__main__":
    for what in sys.argv[1:] or ["cdec", "snow", "inputs", "cwc"]:
        {"cdec": cdec, "snow": snow, "inputs": inputs, "cwc": cwc}[what]()
        print("ok", what)
