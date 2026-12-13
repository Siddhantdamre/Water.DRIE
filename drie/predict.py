"""Command-line prediction without Streamlit.

    python -m drie.predict --rainfall 12 --evaporation 5 --soil 0.2
"""
from __future__ import annotations

import argparse

import pandas as pd

from .core import FEATURES, fixed, true_dry


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rainfall", type=float, default=10.0, help="mm, 0-100")
    ap.add_argument("--temperature", type=float, default=25.0, help="deg C, 10-40")
    ap.add_argument("--evaporation", type=float, default=2.5, help="mm, 0-10")
    ap.add_argument("--soil", type=float, default=0.5, help="soil moisture, 0-1")
    ap.add_argument("--ndwi", type=float, default=0.5, help="0-1")
    a = ap.parse_args(argv)
    x = pd.DataFrame([[a.rainfall, a.temperature, a.evaporation, a.soil, a.ndwi]], columns=FEATURES)
    m = fixed()
    p_lr = m["lr"].predict_proba(m["scaler"].transform(x))[0, 1]
    tree = int(m["tree"].predict(x)[0])
    word = {1: "likely to dry up", 0: "not likely to dry up"}
    print(f"true rule (synthetic labels): {word[int(true_dry(x)[0])]}")
    print(f"depth-3 tree:                 {word[tree]}")
    print(f"logistic regression:          {word[int(p_lr >= 0.5)]} (p={p_lr:.2f})")
    print(f"time-to-dry score (no unit):  {m['reg'].predict(x)[0]:.2f}")
    return tree


if __name__ == "__main__":
    main()
