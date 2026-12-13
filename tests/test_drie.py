import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from drie.checks import permutation_check
from drie.core import FEATURES, fixed, misaligned_fraction, original, true_dry, uniform_grid
from drie.predict import main as predict


@pytest.fixture(scope="module")
def orig():
    return original()


@pytest.fixture(scope="module")
def fix():
    return fixed()


def test_original_pairs_almost_every_smote_row_with_another_rows_label(orig):
    assert misaligned_fraction(orig["X_train"], orig["X_res"], orig["yr_res"]) > 0.99


def test_original_regression_is_worse_than_predicting_the_mean(orig):
    assert r2_score(orig["yr_test"], orig["reg"].predict(orig["Xs_test"])) < 0


def test_fixed_regression_learns_the_target(fix):
    assert r2_score(fix["yr_test"], fix["reg"].predict(fix["X_test"])) > 0.9


def test_alignment_check_separates_the_two(orig, fix):
    rf = lambda: RandomForestRegressor(n_estimators=20, random_state=0)  # noqa: E731
    bad = permutation_check(rf, orig["Xs_train"], orig["yr_res"], n_perm=9)
    good = permutation_check(rf, fix["X_train"], fix["yr_train"], n_perm=9)
    assert bad["p_value"] > 0.05
    assert good["p_value"] == pytest.approx(0.1) and good["observed_r2"] > 0.9


def test_tree_recovers_the_rule_better_than_logistic_regression(fix):
    g = uniform_grid(50_000)
    truth = true_dry(g)
    tree = np.mean(fix["tree"].predict(g[FEATURES]) == truth)
    lr = np.mean(fix["lr"].predict(fix["scaler"].transform(g[FEATURES])) == truth)
    assert tree > 0.99 and tree > lr


def test_cli(capsys):
    assert predict(["--rainfall", "10", "--evaporation", "6", "--soil", "0.1"]) == 1
    assert "likely to dry up" in capsys.readouterr().out
