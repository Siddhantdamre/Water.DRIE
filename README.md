# Water.DRIE: water-body dry-up prediction, audited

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
python -m pytest -q tests                                         # 6 tests, ~35 s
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

- **All data is synthetic.** Inputs are uniform random draws and labels come from a fixed rule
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
bench.py          writes docs/results.json and docs/model.json
docs/index.html   interactive results page
tests/            pytest suite (run in CI on Python 3.10 and 3.12)
drafts/           earlier iterations, see drafts/NOTES.md
Theonlyworkingmodelwaterpredictionmodel.py   original Streamlit app
```
