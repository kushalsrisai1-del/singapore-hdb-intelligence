"""Tests for the remaining-lease experiment's safety checks and statistics."""

import numpy as np
import pandas as pd
import pytest

from hdb import experiment_remaining_lease as XP

ORIGINAL = ["town", "flat_type", "floor_area_sqm", "storey_mid", "remaining_lease_years",
            "flat_model", "lease_commence_year", "time_index", "rpi_lag1"]


def test_only_remaining_lease_is_removed():
    reduced = XP.experiment_features(ORIGINAL)
    assert reduced == [f for f in ORIGINAL if f != "remaining_lease_years"]
    assert len(reduced) == len(ORIGINAL) - 1


def test_missing_feature_raises():
    with pytest.raises(ValueError):
        XP.experiment_features(["town", "flat_type"])


def test_test_year_rows_are_rejected():
    ok = pd.DataFrame({"year": [2017, 2025]})
    XP.assert_no_test_rows(ok)
    with pytest.raises(RuntimeError, match="2026"):
        XP.assert_no_test_rows(pd.DataFrame({"year": [2025, 2026]}))


def test_paired_bootstrap_known_difference():
    y = np.full(200, 100.0)
    a = y + 10  # every error 10
    b = y + 6   # every error 6 -> MAE change exactly -4
    res = XP.paired_bootstrap(y, a, b, n=200)
    assert res["mae_change"] == pytest.approx(-4.0)
    assert res["ci95_low"] == pytest.approx(-4.0) and res["ci95_high"] == pytest.approx(-4.0)
    assert res["share_of_sales_improved"] == 1.0


def test_paired_bootstrap_interval_contains_zero_for_no_difference():
    rng = np.random.default_rng(0)
    y = rng.normal(500, 50, 1000)
    a = y + rng.normal(0, 20, 1000)
    b = y + rng.permutation(a - y)  # same errors in a different order: no real difference
    res = XP.paired_bootstrap(y, a, b, n=500)
    assert res["ci95_low"] < 0 < res["ci95_high"]
