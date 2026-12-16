"""Tests for model classes and the evaluation metrics."""

import numpy as np
import pandas as pd
import pytest

from hdb import evaluate as E
from hdb.models import GroupMedianBaseline, LogTargetRegressor, build_model


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "town": rng.choice(["A", "B", "C"], n),
        "flat_type": rng.choice(["3 ROOM", "4 ROOM"], n),
        "flat_model": rng.choice(["IMPROVED", "MODEL A"], n),
        "floor_area_sqm": rng.uniform(60, 120, n),
        "storey_mid": rng.choice([2.0, 8.0, 14.0], n),
        "remaining_lease_years": rng.uniform(50, 95, n),
        "lease_commence_year": rng.integers(1975, 2018, n).astype(float),
        "time_index": rng.integers(0, 96, n),
        "rpi_lag1": rng.uniform(130, 200, n),
    })
    df["resale_price"] = (3000 * df["floor_area_sqm"]
                          * df["town"].map({"A": 1.0, "B": 1.3, "C": 1.6})
                          * (1 + 0.01 * df["storey_mid"])) * rng.lognormal(0, 0.03, n)
    return df


FEATS = ["town", "flat_type", "flat_model", "floor_area_sqm", "storey_mid",
         "remaining_lease_years", "lease_commence_year", "time_index"]


def test_baseline_uses_recent_group_median_and_fallbacks():
    X = pd.DataFrame({"town": ["A", "A", "A", "B"], "flat_type": ["4 ROOM"] * 3 + ["3 ROOM"],
                      "time_index": [0, 95, 95, 95]})
    y = [999_999, 500_000, 600_000, 300_000]  # first row is old: ignored
    m = GroupMedianBaseline(recent_months=12).fit(X, y)
    new = pd.DataFrame({"town": ["A", "C", "Z"], "flat_type": ["4 ROOM", "3 ROOM", "5 ROOM"],
                        "time_index": [100] * 3})
    # A/4R -> 550k; C/3R unseen -> 3-room fallback 300k; 5-room unseen -> global median
    assert m.predict(new).tolist() == [550_000, 300_000, 500_000]


def test_log_target_regressor_returns_sgd_scale():
    df = synthetic()
    m = build_model("linear_regression", FEATS).fit(df, df["resale_price"])
    pred = m.predict(df)
    assert pred.min() > 50_000 and pred.max() < 2_000_000
    assert E.regression_metrics(df["resale_price"], pred)["r2"] > 0.8


def test_index_adjusted_target_scales_with_index():
    df = synthetic()
    m = build_model("linear_regression", FEATS, index_col="rpi_lag1").fit(df,
                                                                          df["resale_price"])
    row = df.iloc[[0]].copy()
    higher = row.assign(rpi_lag1=row["rpi_lag1"] * 1.1)
    # The model learns price relative to the index, so +10% index -> +10% prediction
    assert m.predict(higher)[0] / m.predict(row)[0] == pytest.approx(1.1, rel=1e-6)


@pytest.mark.parametrize("name", ["linear_regression", "random_forest", "gradient_boosting"])
def test_all_models_fit_and_beat_baseline(name):
    df = synthetic(900)
    tr, te = df.iloc[:700], df.iloc[700:]
    params = {"random_forest": {"n_estimators": 20}, "gradient_boosting": {"max_iter": 100}}
    m = build_model(name, FEATS, **params.get(name, {})).fit(tr, tr["resale_price"])
    base = build_model("baseline", FEATS).fit(tr, tr["resale_price"])
    mae = E.regression_metrics(te["resale_price"], m.predict(te))["mae"]
    base_mae = E.regression_metrics(te["resale_price"], base.predict(te))["mae"]
    assert mae < base_mae


def test_unknown_category_at_prediction_does_not_crash():
    df = synthetic()
    m = build_model("gradient_boosting", FEATS, max_iter=50).fit(df, df["resale_price"])
    new = df.iloc[[0]].assign(town="NEW TOWN", flat_model="NEW MODEL")
    assert np.isfinite(m.predict(new)).all()


def test_unknown_model_name():
    with pytest.raises(ValueError):
        build_model("deep_magic", FEATS)


def test_log_target_regressor_requires_fit():
    m = LogTargetRegressor(build_model("baseline", FEATS))
    with pytest.raises(AttributeError):
        m.predict(synthetic(5))


def test_regression_metrics_known_values():
    m = E.regression_metrics([100, 200, 300], [110, 190, 300])
    assert m["mae"] == pytest.approx(20 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(200 / 3))
    assert m["r2"] == pytest.approx(1 - 200 / 20000)
    assert m["within_10pct"] == pytest.approx(100.0)
    assert m["mean_error"] == pytest.approx(0.0)


def test_regression_metrics_empty_raises():
    with pytest.raises(ValueError):
        E.regression_metrics([], [])


def test_grouped_metrics_and_large_errors():
    df = pd.DataFrame({"town": ["A", "A", "B"], "resale_price": [100.0, 100.0, 100.0],
                       "predicted_price": [110.0, 90.0, 150.0]})
    g = E.grouped_metrics(df, "town").set_index("town")
    assert g.loc["A", "mae"] == 10 and g.loc["B", "mae"] == 50
    big = E.large_errors(df, 20)
    assert big["town"].tolist() == ["B"]
