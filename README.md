# Water.DRIE: keep the lake alive

[![ci](https://github.com/Siddhantdamre/Water.DRIE/actions/workflows/ci.yml/badge.svg)](https://github.com/Siddhantdamre/Water.DRIE/actions/workflows/ci.yml)

**[Try to save Lake Oroville](https://siddhantdamre.github.io/Water.DRIE/)** · [Open the full planner](https://siddhantdamre.github.io/Water.DRIE/planner.html)

[![Columns of water, one per past year, against the line the lake must not cross](docs/media/lake.jpg)](https://siddhantdamre.github.io/Water.DRIE/)

Water.DRIE answers two questions about a real reservoir: how likely is it to run low in the next 30 to 180 days, and how much water must be saved each day to stop that?

## A real example

On 5 August 2021, the power plant at Lake Oroville in California [shut down for low water](https://resources.ca.gov/Home/News/News-Releases/2021/Aug-21/Hyatt-Statement) for the first time. Using only what was known on 28 April, 100 days earlier:

- 29 of 33 replayed years fell to that level by the end of October.
- Saving 4,368 acre-feet a day from that day would have kept nine in ten of them above it.
- Waiting until 1 July raised that to 10,459 a day.

Asked every day whether the lake would reach that level within 90 days, each method warned without a break from:

| Method | Warned from |
|---|---|
| Water.DRIE with snow | 24 May (73 days ahead) |
| Usual change for the season | 6 June (60) |
| Last 30 days continued | 12 June (54) |

## How it works

1. Take today's water level.
2. Replay how the lake changed from this date in every earlier year. Each year gives one possible future.
3. Shift each one for this year's mountain snow, which becomes summer water.
4. Count how many cross the line. For each, work out the smallest daily saving that would have prevented it.

## How good is it?

Tested on 12 California reservoirs, every week from 2010 to 2026, using only data available on each day. The Brier score is the average squared error of the stated chance, so lower is better. Skill compares it with always quoting the average: 0 is no better, 1 is perfect.

| Method | 30 days | 60 days | 90 days | 180 days |
|---|--:|--:|--:|--:|
| **Water.DRIE** | **0.0108** (skill 0.50) | **0.0201** (0.52) | **0.0296** (0.52) | **0.0549** (0.49) |
| Boosted trees | 0.0129 | 0.0213 | 0.0318 | 0.0719 |
| Logistic regression | 0.0126 | 0.0270 | 0.0398 | 0.0686 |
| Usual change for the season | 0.0161 | 0.0308 | 0.0426 | 0.0819 |
| Last 30 days continued | 0.0219 | 0.0635 | 0.1077 | 0.2400 |

- Boosted trees are clearly beaten at 30 and 180 days. At 60 and 90 days it is a tie.
- Plans that promised 90% held in 94 to 96% of cases, but asked for about four times the water that hindsight says was needed. They are careful, not cheap.
- Snow clearly helps only at 180 days.
- In India's 2024 summer, it caught 3 of the 9 reservoirs that ran nearly empty, with 1 false alarm. The usual reading of the official bulletin caught 5, with 14 false alarms.

[Method and full results](docs/METHOD.md), with confidence intervals, and [research notes](docs/RESEARCH.md).

## Limits

- It sees past storage and snow only: no weather forecast, rain or inflow. Adding rain, runoff or dry soil did not improve it in testing.
- It assumes operators behave as in past years. In 2022 it expected Shasta to run low in every replayed year, and the lake stayed above the line. You can replay that miss on the live page.
- It assumes saved water stays in the lake.
- The weekly test cases overlap. Behind them are 48 separate crossings.

## Run it

```bash
git clone https://github.com/Siddhantdamre/Water.DRIE
cd Water.DRIE
pip install -r requirements.txt
python -m pytest -q tests             # no download; a few tests need Node
python -m http.server -d docs 8000    # the live page at http://localhost:8000
```

To rebuild every result from the public records (about 92 MB, then about 2 minutes):

```bash
pip install pypdf
python -m drie.fetch
python bench_reservoir.py
```

To use your own reservoir, paste its dates and storage into the [planner](https://siddhantdamre.github.io/Water.DRIE/planner.html). The data stays in your browser.

| Path | What is there |
|---|---|
| [`drie/`](drie) | forecast, snow correction, savings plans, accounting, data download |
| [`docs/`](docs) | live page, planner and every result as JSON |
| [`tests/`](tests) | includes checks that the browser and Python give the same numbers |
| [`docs/AUDIT_NOTES.md`](docs/AUDIT_NOTES.md) | earlier work: finding a label bug in the original model |
| [`drafts/`](drafts) | earlier versions |

## Credits

Storage and snow surveys: California Data Exchange Center, Department of Water Resources. Indian reservoir bulletins: Central Water Commission.

MIT License.
