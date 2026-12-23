# Water.DRIE: will this reservoir run dry, and how sure are we?

**[Open the savings planner](https://siddhantdamre.github.io/Water.DRIE/planner.html)**: pick a reservoir and a line it must not cross, and get the chance of crossing, the daily saving that prevents it, what waiting costs, and a water ledger. It also takes your own CSV, which stays in your browser.

**On real data.** Water.DRIE now forecasts the probability that a reservoir falls below a critical level within 30 to 180 days. It is tested on 40 years of daily storage at 12 major California reservoirs and on India's 2024 summer, when Central Water Commission (CWC) bulletins showed southern storage at 14% and several reservoirs empty.

**How it works** (`drie/reservoir.py`): from today's storage, it replays how storage changed from the same calendar date in every earlier year. That gives one possible path per year, and the share of paths that cross the line is the probability. This is the ensemble-streamflow-prediction idea US river forecast centres use, applied to storage. The spread factor and an isotonic calibration map are fitted on 1996–2009 only. All results below are from 2010–2026, and each forecast uses only years before it and readings up to that day.

**Snow** (`drie/snow.py`): in spring, much of the summer's water is still on the mountain. Each earlier year's path is moved to where it would be with this year's snow, using a straight line fitted across those years. The snow figure comes from 189 manual survey courses above 11 of the reservoirs, measured around the 1st of February to May. A survey counts only from 10 days after it was taken, and "normal" uses only earlier years. San Luis is filled by pumps, so it has none.

**California, 12 reservoirs, threshold 30% of capacity, weekly forecasts 2010–2026** (`docs/results_reservoir.json`):

| horizon | cases (crossed) | **Water.DRIE** | without snow | boosted trees | logistic regression | average change | 30-day trend |
|---|---|---|---|---|---|---|---|
| 30 days | 9,544 (212) | **0.0108** (skill 0.50) | 0.0111 | 0.0129 | 0.0126 | 0.0161 | 0.0219 |
| 60 days | 9,500 (419) | **0.0201** (0.52) | 0.0213 | 0.0213 | 0.0270 | 0.0308 | 0.0635 |
| 90 days | 9,445 (623) | **0.0296** (0.52) | 0.0315 | 0.0318 | 0.0398 | 0.0426 | 0.1077 |
| 180 days | 9,306 (1,150) | **0.0549** (0.49) | 0.0589 | 0.0719 | 0.0686 | 0.0819 | 0.2400 |

Brier score, lower is better; skill is against always forecasting the base rate. Both machine-learning models get the same storage, trend, season and snow inputs and are trained on 1996–2009. The cases are weekly and overlap: behind them are only **48 distinct crossings**, so the intervals below resample whole years.

**What is and is not clear** (95% intervals):

- **Snow helps at every horizon, but clearly only at 180 days** (gain 0.0009 to 0.0077). At 30, 60 and 90 days the interval includes zero. Much of the gain comes from 2014, 2021 and 2023; in 2013 snow made the forecast worse.
- **Boosted trees** are clearly beaten at 30 and 180 days. At 60 and 90 days it is a tie.
- Logistic regression, average change and trend are clearly beaten at every horizon.

The snow design (strength of the correction, spread) was chosen on 1996–2009 from 20 settings and then tested once. The calibration correction is fitted separately for each horizon, which could make a longer window look safer than a shorter one; the browser planner takes the larger value.

Official forecasts also use rain and river runoff, and research points to dry soils after a drought. None of the three improved on snow alone in 1996–2009, so they were left out: see [the research notes](docs/RESEARCH.md) and `bench_inputs.py`.

## Planning: how much must be saved?

For one storage path, the smallest constant daily saving that keeps it above a line has an exact answer: the largest value of (line − storage on day k) / (days of saving by day k). `drie/plan.py` computes it for every replayed year; the saving for "at most 10% risk" is the 90% quantile.

Backtest at a 90% promise, 2010–2026: would each plan have kept the *actual* path above the line? Only cases with at least a 10% raw chance of crossing count.

| plan | 30 days: held (water used) | 60 days | 90 days | 180 days |
|---|---|---|---|---|
| **ensemble with snow** (used in the planner) | 94% (3.9×) | 95% (4.0×) | 96% (3.9×) | 96% (4.0×) |
| ensemble without snow | 96% (4.2×) | 97% (4.3×) | 97% (4.3×) | 96% (4.1×) |
| ensemble quantile tuned on 1996–2009, no snow | 84% (1.7×) | 84% (2.0×) | 84% (2.2×) | 91% (3.1×) |
| average path + margin tuned on 1996–2009 | 88% (2.2×) | 88% (2.3×) | 91% (2.7×) | 93% (3.0×) |
| average path alone | 78% (1.4×) | 77% (1.5×) | 78% (1.5×) | 76% (1.5×) |

Water used is relative to perfect hindsight. **Tuning failed:** a quantile that kept 90% in 1996–2009 kept only 84% up to 90 days in the drier years after. The untuned ensemble keeps its promise but asks for about four times the water hindsight needed, and snow barely changes that. The average path plus a margin nearly keeps the promise for less water, so the ensemble is the cautious choice, not the efficient one. The planner's default was picked after seeing an earlier version of this table.

## Accounting: what is a warning worth?

`drie/accounting.py` has three parts:

- **Ledger:** opening + gains − draws = closing for each month, next to the usual change for that month. It refuses months with missing days. Only storage is measured, so gains and draws are net daily changes.
- **Cheapest plan:** the saving that minimises water bought plus chance of crossing × loss.
- **Value of a warning:** acting costs C, an unprotected crossing costs L, and you act when the chance is at least C/L. Value 1 is a perfect forecast; 0 is no better than always or never acting.

| value | Water.DRIE | without snow | boosted trees | average change | trend |
|---|---|---|---|---|---|
| 90 days, C/L = 0.1 | 0.78 | 0.73 | 0.70 | 0.61 | 0.51 |
| 90 days, C/L = 0.5 | 0.37 | 0.36 | 0.40 | 0.35 | −0.63 |
| 180 days, C/L = 0.1 | 0.74 | 0.67 | 0.54 | 0.46 | 0.14 |
| 180 days, C/L = 0.5 | 0.39 | 0.36 | 0.26 | 0.34 | −0.94 |

When a miss costs ten times a warning, the probability earns its keep. At even stakes and 90 days, simpler methods do as well.

## Real cases

**Oroville, 2021.** On 5 August 2021 the Hyatt Powerplant at Lake Oroville went offline for low water for the first time (lake about 641 ft; [DWR](https://resources.ca.gov/Home/News/News-Releases/2021/Aug-21/Hyatt-Statement)). Asked daily whether the lake would reach that level, and warning every day until it did:

| method | 90-day question: warned from | 180-day question: warned from |
|---|---|---|
| Water.DRIE with snow | 24 May (73 days ahead) | 27 April (100 days) |
| Water.DRIE without snow | 4 June (62) | 28 April (99) |
| historical average change | 6 June (60) | 7 May (90) |
| trend extended | 12 June (54) | 21 May (76) |

DWR's own operators also projected the shutdown months ahead. The point is a transparent method that needs only public storage and snow records.

Asked on 28 April 2021 to stay above that level until 31 October at 90% confidence, the planner says 4,368 acre-feet a day (chance of crossing 88%, or 79% without the snow data). Asked on 1 July it says 10,459, and by then waiting 30 more days is too late. Hindsight needed only 508 a day from April, but the real path already includes the cuts operators made that summer.

**India, 2024** (`drie/india.py`, all 150 CWC reservoirs). The question, asked on 28 March: which reservoirs will be at or below 5% of live capacity on 30 May? 139 were above 5% on the issue date, and 9 crossed.

| method | Brier (skill) | caught | warnings | false |
|---|---|---|---|---|
| bulletin reading: storage under 60% of the 10-year normal | 0.130 (−1.14) | 5/9 | 19 | 14 |
| trend extended | 0.209 (−2.45) | 4/9 | 28 | 24 |
| normal seasonal drawdown | 0.050 (0.17) | 3/9 | 4 | 1 |
| **Water.DRIE** (drawdown + errors from a January–March window) | **0.048 (0.21)** | 3/9 | 4 | 1 |

Issued on 7 March for 9 May, Water.DRIE's skill is 0.45 against −0.72 for the bulletin reading. At a 50% cut it is cautious: it caught 3 of the 9, and gave the others probabilities of 2–37%. Nanak Sagar, which reached 0%, got 67%. The full list is in the JSON. India has one season of weekly data here, so the probability comes from a cross-reservoir error window, not from past years.

### Limits

- The planner assumes saved water stays in the lake: no spill, no extra evaporation, no downstream duty.
- It sees past storage and snow surveys only: no weather forecast, rain, soil moisture or inflow data. Snow is not used from October until the February survey is known, nor for your own CSV.
- California's threshold (30% of capacity) is a generic stress line, not each dam's operating rule. Oroville's is real.
- The analog method assumes this year's operations resemble past years'. Rule changes, new rating curves (Oroville from July 2024) and extreme years outside the record are not handled.
- Each CWC bulletin reports the reservoirs' latest readings, sometimes a few days old. The bulletins' 10-year averages are used as known climatology.
- Logger glitches (a day of zeros; 1985 records) are removed by documented rules: `causal` for forecasts (past readings only) and `despike` for outcomes and past years.

### Reproduce

```bash
pip install -r requirements.txt pypdf
python -m drie.fetch          # CDEC storage (~11 MB) + snow surveys (~3 MB) + CWC bulletins (26 PDFs, ~78 MB), into data/ (gitignored)
python bench_reservoir.py     # ~2 min, writes docs/results_reservoir.json and docs/planner_data.js
python -m pytest -q tests
```

---

## The original audit (synthetic data)

**Headline.** The app's "time to dry up" model was trained on scrambled labels: after SMOTE, a
`np.repeat` line gives **99.9%** of its training rows another row's label, so its test R² is
**-0.20** (worse than always predicting the average). With the labels lined up again: **0.93**.
A label-alignment check that needs no ground truth catches it: the script's training pairs do no better than 19 shuffled copies (p = 0.10).

The dry/not-dry classifier is fine but limited: logistic regression agrees with the labelling rule on
**92.4%** of 200,000 fresh points, barely above always answering "not dry" (91.7%). A depth-3 tree
rediscovers the rule (thresholds 29.3 / 0.40 / 3.04 vs the true 30 / 0.4 / 3) and agrees on **99.8%**.

Every number comes from `docs/results.json`, written by `python bench.py`.

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -q tests                                         # 26 tests; one group needs node
python bench.py                                                   # rewrites docs/results.json + docs/model.json, ~2 min
python -m drie.predict --rainfall 10 --evaporation 6 --soil 0.1   # CLI prediction, no Streamlit
python -m http.server -d docs 8000                                # interactive page at http://localhost:8000
```

The original Streamlit app still runs unchanged: `pip install streamlit && streamlit run Theonlyworkingmodelwaterpredictionmodel.py`.

## What was wrong, and the fix

| Problem in `Theonlyworkingmodelwaterpredictionmodel.py` | Effect | Fix (`drie/core.py`) |
|---|---|---|
| `np.repeat(y_train_reg, 2)[:n]` after SMOTE repeats each label in place (`a,a,b,b,...`) instead of following the rows | 99.9% of regression rows mislabelled; test R² -0.20 | train the regressor on the real rows with their own labels (no SMOTE for regression) |
| classification report printed on the SMOTE training rows | no held-out number shown | score on the 200-row test split and on 200,000 fresh points |
| logistic regression for an AND of three thresholds | a straight boundary cuts the corners of the box (red area on the demo page) | depth-3 decision tree |
| models retrained on every Streamlit interaction | slow | CLI trains once per call; tests cover it |

## The idea worth stealing: an alignment check with no ground truth

`drie/checks.py::permutation_check` cross-validates a model on the labels you have, then on k
shuffled copies. If the real pairs do no better than shuffled ones, features and labels are not
lined up: a bad resample, a broken merge, an index reset. It costs k extra fits and needs nothing
but the training data. Here it flags the script's pairs (CV R² -0.131 vs best shuffled -0.116) and passes the fixed ones (0.955 vs -0.085, p = 0.05, the smallest possible with 19 shuffles).

## Demo

`docs/index.html` (GitHub Pages ready): move the sliders, compare the true rule, logistic
regression and the tree, and see a map of where logistic regression disagrees with the rule. The
browser evaluates the exported models in `docs/model.json`; nothing is sent anywhere.

## Limitations (read these)

- **The audit below uses synthetic data** (the real-data work is above). Inputs are uniform random draws and labels come from a fixed rule
  (`rainfall < 30 and evaporation > 3 and soil moisture < 0.4`), so a high score shows the pipeline
  works, not that it predicts real droughts. Real water-balance or satellite (NDWI) series are the next step.
- The regression target, shown in the app as "days", is `rainfall / (evaporation + 1) * (1 + soil moisture)`. It has no time unit.
- Temperature and NDWI do not enter either label, so any importance a model gives them is noise.
- Numbers come from one fixed data seed (42, as in the script). CI checks they reproduce within 0.02.

## Layout

```
drie/core.py      original pipeline (headless, unchanged logic) + fixed pipeline
drie/checks.py    permutation alignment check
drie/predict.py   CLI
drie/reservoir.py real-data analog forecast, baselines, scoring (CDEC)
drie/snow.py      snow index and the correction it makes (drie/snow_courses.txt lists the courses)
drie/plan.py      savings needed to stay above a line
drie/accounting.py ledger, cheapest plan, value of a warning
drie/study.py     held-out comparison and plan backtest
drie/india.py     CWC 2024 case study
docs/planner.html the planner; docs/engine.js is the same maths in JavaScript
drie/cwc.py       CWC bulletin parser
drie/fetch.py     downloads the real data
bench_reservoir.py writes docs/results_reservoir.json
bench_inputs.py   tests rain, runoff and dry-soil inputs; writes docs/results_inputs.json
bench.py          writes docs/results.json and docs/model.json
docs/index.html   interactive results page
tests/            pytest suite (run in CI on Python 3.10 and 3.12)
drafts/           earlier iterations, see drafts/NOTES.md
Theonlyworkingmodelwaterpredictionmodel.py   original Streamlit app
```
