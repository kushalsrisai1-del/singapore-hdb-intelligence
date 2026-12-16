"""Tests for model data preparation, especially leakage protection."""

import pandas as pd
import pytest

from hdb import features as F


def make_rows(months):
    n = len(months)
    return pd.DataFrame({
        "month": pd.to_datetime(months),
        "year": pd.to_datetime(months).year,
        "town": ["A"] * n, "flat_type": ["4 ROOM"] * n, "flat_model": ["MODEL A"] * n,
        "floor_area_sqm": [90.0] * n, "storey_mid": [8.0] * n,
        "remaining_lease_years": [80.0] * n, "lease_commence_year": [2000] * n,
        "block": ["1"] * n, "street_name": ["S"] * n, "storey_range": ["07 TO 09"] * n,
        "is_exact_duplicate": [False] * n, "is_partial_month": [False] * n,
        "resale_price": [500000.0] * n,
    })


@pytest.fixture
def rpi():
    quarters = pd.period_range("2016Q1", "2026Q3", freq="Q")
    return pd.DataFrame({"year": quarters.year, "quarter": quarters.quarter,
                         "rpi": range(100, 100 + len(quarters))})


def test_time_index():
    df = F.add_time_index(make_rows(["2017-01-01", "2017-12-01", "2026-11-01"]))
    assert df["time_index"].tolist() == [0, 11, 118]


def test_rpi_lag_uses_previous_quarter_only(rpi):
    df = make_rows(["2025-01-01", "2025-03-01", "2025-04-01"])
    out = F.add_rpi_lag(df, rpi, 1)
    lookup = rpi.set_index(["year", "quarter"])["rpi"]
    # Jan and Mar 2025 (Q1) -> 2024 Q4; Apr 2025 (Q2) -> 2025 Q1
    assert out["rpi_lag1"].tolist() == [lookup[(2024, 4)], lookup[(2024, 4)], lookup[(2025, 1)]]
    out2 = F.add_rpi_lag(df, rpi, 2)
    assert out2["rpi_lag2"].iloc[0] == lookup[(2024, 3)]


def test_rpi_lag_zero_is_rejected(rpi):
    with pytest.raises(ValueError, match="not yet published"):
        F.add_rpi_lag(make_rows(["2025-01-01"]), rpi, 0)


def test_prepare_excludes_partial_month_and_old_years(rpi):
    df = make_rows(["2016-06-01", "2017-01-01", "2026-11-01", "2026-12-01"])
    df.loc[3, "is_partial_month"] = True
    out = F.prepare_model_data(df, rpi)
    assert out["month"].dt.strftime("%Y-%m").tolist() == ["2017-01", "2026-11"]
    assert "price_per_sqm" not in out.columns  # price-derived features never enter


def test_prepare_raises_when_index_missing(rpi):
    df = make_rows(["2027-03-01"])  # needs 2026 Q4 index, not available
    with pytest.raises(ValueError, match="Missing lagged index"):
        F.prepare_model_data(df, rpi)


def test_split_is_time_ordered(rpi):
    months = ["2017-01-01", "2024-12-01", "2025-01-01", "2025-12-01", "2026-01-01"]
    parts = F.split(F.prepare_model_data(make_rows(months), rpi))
    assert len(parts["train"]) == 2 and len(parts["validation"]) == 2
    assert len(parts["test"]) == 1
    assert parts["train"]["month"].max() < parts["validation"]["month"].min()
