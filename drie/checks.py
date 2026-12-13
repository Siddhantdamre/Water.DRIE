"""A label-alignment check that needs no ground truth.

If features and labels have been paired up wrongly (a misaligned resample, a
bad merge, a shuffled column), a model trained on them does no better than a
model trained on deliberately shuffled labels. So: cross-validate the model on
the labels you have, then on k random permutations of them, and compare.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import cross_val_score


def permutation_check(make_model, X, y, n_perm: int = 19, cv: int = 3, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    observed = float(np.mean(cross_val_score(make_model(), X, y, cv=cv, scoring="r2")))
    null = [float(np.mean(cross_val_score(make_model(), X, rng.permutation(y), cv=cv, scoring="r2")))
            for _ in range(n_perm)]
    # p-value with the +1 correction: smallest possible is 1/(n_perm+1)
    p = (1 + sum(v >= observed for v in null)) / (n_perm + 1)
    return dict(observed_r2=observed, null_r2_max=max(null), null_r2_mean=float(np.mean(null)), p_value=p)
