"""Reproduce every number in the README: python bench.py  (writes docs/results.json and docs/model.json)."""
from __future__ import annotations

import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, r2_score, recall_score
from sklearn.tree import export_text

from drie.checks import permutation_check
from drie.core import FEATURES, fixed, misaligned_fraction, original, true_dry, true_time, uniform_grid


def cls_metrics(y, p):
    return dict(accuracy=accuracy_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p),
                recall_dry=recall_score(y, p))


def main():
    o, f = original(), fixed()
    grid = uniform_grid()
    g_true, g_time = true_dry(grid), true_time(grid)
    out = {"n_rows": 1000, "test_rows": int(len(o["X_test"])), "dry_rate": float(true_dry(o["X"]).mean()),
           "grid_points": len(grid)}

    # --- regression: the script's model vs the fixed one -------------------------------------
    # The script gives RandomForestRegressor no random_state, but np.random.seed(42) in the data
    # step seeds the global generator it falls back to, so the result is the same on every run.
    r2_orig = [r2_score(o["yr_test"], original()["reg"].predict(o["Xs_test"])) for _ in range(2)]
    assert r2_orig[0] == r2_orig[1]
    out["regression"] = {
        "misaligned_training_rows": misaligned_fraction(o["X_train"], o["X_res"], o["yr_res"]),
        "script_test_r2": r2_orig[0],
        "fixed_test_r2": r2_score(f["yr_test"], f["reg"].predict(f["X_test"])),
        "fixed_grid_r2": r2_score(g_time, f["reg"].predict(grid[FEATURES])),
    }
    # --- the alignment check, run on the script's training data and on the fixed one -------
    rf = lambda: RandomForestRegressor(n_estimators=50, random_state=0)  # noqa: E731
    out["alignment_check"] = {
        "script_training_pairs": permutation_check(rf, o["Xs_train"], o["yr_res"]),
        "fixed_training_pairs": permutation_check(rf, f["X_train"], f["yr_train"]),
    }
    # --- classification -------------------------------------------------------------------------
    out["classification"] = {
        "script_report_on_training_rows": cls_metrics(o["yc_res"], o["clf"].predict(o["Xs_train"])),
        "script_lr_on_test": cls_metrics(o["yc_test"], o["clf"].predict(o["Xs_test"])),
        "lr_on_grid": cls_metrics(g_true, f["lr"].predict(f["scaler"].transform(grid[FEATURES]))),
        "tree_on_test": cls_metrics(f["yc_test"], f["tree"].predict(f["X_test"])),
        "tree_on_grid": cls_metrics(g_true, f["tree"].predict(grid[FEATURES])),
        "tree_rules": export_text(f["tree"], feature_names=FEATURES, decimals=3),
        "always_wet_on_grid": cls_metrics(g_true, np.zeros_like(g_true)),
    }
    with open("docs/results.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)

    # export the two classifiers for the browser demo
    t = f["tree"].tree_
    model = {
        "features": FEATURES,
        "lr": {"mean": f["scaler"].mean_.tolist(), "scale": f["scaler"].scale_.tolist(),
               "coef": f["lr"].coef_[0].tolist(), "intercept": float(f["lr"].intercept_[0])},
        "tree": {"left": t.children_left.tolist(), "right": t.children_right.tolist(),
                 "feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
                 "value": [v[0].tolist() for v in t.value]},
    }
    with open("docs/model.json", "w") as fh:
        json.dump(model, fh)

    print(json.dumps({k: v for k, v in out.items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
