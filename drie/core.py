"""Headless version of Theonlyworkingmodelwaterpredictionmodel.py, plus a fixed pipeline.

`original()` runs the script's data generation and training exactly as written
(same seeds, same SMOTE call, same label-repeat line), without Streamlit.
`fixed()` changes only what is wrong:
  * the regression model is trained on the real training rows and their own
    labels (the script trains it on SMOTE rows paired with labels from other rows)
  * the classifier is scored on the held-out test rows (the script shows a
    report on its own SMOTE training rows)
  * a depth-3 decision tree is compared with logistic regression, because the
    label is an AND of three thresholds, which a linear boundary cannot draw
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["rainfall_mm", "temperature_avg", "evaporation_rate_mm", "soil_moisture", "ndwi"]
RANGES = {"rainfall_mm": (0, 100), "temperature_avg": (10, 40), "evaporation_rate_mm": (0, 10),
          "soil_moisture": (0, 1), "ndwi": (0, 1)}


def true_dry(X: pd.DataFrame) -> np.ndarray:
    """The rule the script uses to create its labels."""
    return ((X["rainfall_mm"] < 30) & (X["evaporation_rate_mm"] > 3) & (X["soil_moisture"] < 0.4)).astype(int).to_numpy()


def true_time(X: pd.DataFrame) -> np.ndarray:
    """The script's regression target (it labels this 'days'; see README)."""
    return (X["rainfall_mm"] / (X["evaporation_rate_mm"] + 1) * (1 + X["soil_moisture"])).to_numpy()


def make_data(seed: int = 42, n: int = 1000) -> pd.DataFrame:
    """Identical draws to the script's load_and_preprocess_data (np.random.seed(42))."""
    np.random.seed(seed)
    return pd.DataFrame({
        "rainfall_mm": np.random.uniform(0, 100, n),
        "temperature_avg": np.random.uniform(10, 40, n),
        "evaporation_rate_mm": np.random.uniform(0, 10, n),
        "soil_moisture": np.random.uniform(0, 1, n),
        "ndwi": np.random.uniform(0, 1, n),
    })


def split(X: pd.DataFrame):
    y_c = pd.Series(true_dry(X), index=X.index)
    y_r = pd.Series(true_time(X), index=X.index)
    return train_test_split(X, y_c, y_r, test_size=0.2, random_state=42)


def original(seed: int = 42) -> dict:
    X = make_data(seed)
    X_train, X_test, yc_train, yc_test, yr_train, yr_test = split(X)
    smote = SMOTE(random_state=42)
    X_res, yc_res = smote.fit_resample(X_train, yc_train)
    # the script's line, verbatim:
    yr_res = np.repeat(yr_train, np.ceil(len(X_res) / len(yr_train)).astype(int))[:len(X_res)]
    scaler = StandardScaler()
    Xs_train = scaler.fit_transform(X_res)
    Xs_test = scaler.transform(X_test)
    clf = LogisticRegression().fit(Xs_train, yc_res)
    reg = RandomForestRegressor().fit(Xs_train, yr_res)  # no random_state in the script
    return dict(X=X, X_train=X_train, X_test=X_test, X_res=X_res, yc_res=yc_res,
                yr_res=np.asarray(yr_res), yc_test=yc_test, yr_test=yr_test,
                scaler=scaler, clf=clf, reg=reg, Xs_train=Xs_train, Xs_test=Xs_test)


def fixed(seed: int = 42) -> dict:
    X = make_data(seed)
    X_train, X_test, yc_train, yc_test, yr_train, yr_test = split(X)
    X_res, yc_res = SMOTE(random_state=42).fit_resample(X_train, yc_train)  # SMOTE for the classifier only
    scaler = StandardScaler().fit(X_res)
    lr = LogisticRegression().fit(scaler.transform(X_res), yc_res)
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_res, yc_res)  # trees need no scaling
    reg = RandomForestRegressor(random_state=0).fit(X_train, yr_train)              # real rows, own labels
    return dict(X=X, X_train=X_train, X_test=X_test, yc_test=yc_test, yr_test=yr_test,
                yr_train=yr_train, scaler=scaler, lr=lr, tree=tree, reg=reg)


def misaligned_fraction(X_train: pd.DataFrame, X_res: pd.DataFrame, yr_res: np.ndarray) -> float:
    """Share of SMOTE training rows whose regression label is not their own."""
    return float(np.mean(~np.isclose(true_time(X_res), yr_res)))


def uniform_grid(n: int = 200_000, seed: int = 1) -> pd.DataFrame:
    """Fresh points over the whole input box, for grading against the true rule."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({k: rng.uniform(lo, hi, n) for k, (lo, hi) in RANGES.items()})
