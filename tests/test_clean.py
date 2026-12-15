import math

import numpy as np
import pandas as pd
import pytest

from hdb.clean import (
    CleaningError,
    clean_price_index,
    clean_resale,
    combine,
    estimate_remaining_lease,
    parse_remaining_lease,
    parse_storey_range,
    partial_month_start,
)
from hdb.config import get_dataset


@pytest.mark.parametrize("text, expected", [
    ("61 years 04 months", 61 + 4 / 12),
    ("62 years 01 month", 62 + 1 / 12),
    ("63 years", 63.0),
    ("70", 70.0),
    (" 70 ", 70.0),
])
def test_parse_remaining_lease_formats(text, expected):
    assert parse_remaining_lease(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", [None, np.nan, "", "unknown", "years"])
def test_parse_remaining_lease_invalid_is_nan(text):
    assert math.isnan(parse_remaining_lease(text))


def test_parse_storey_range():
    out = parse_storey_range(pd.Series(["07 TO 09", "01 TO 05", "bad"]))
    assert out["storey_lower"].tolist()[:2] == [7, 1]
    assert out["storey_upper"].tolist()[:2] == [9, 5]
    assert out["storey_mid"].tolist()[:2] == [8.0, 3.0]
    assert out.iloc[2].isna().all()


def test_estimate_remaining_lease_mid_year_assumption():
    month = pd.Series(pd.to_datetime(["2000-07-01", "2000-01-01"]))
    est = estimate_remaining_lease(month, pd.Series([1990.0, 1990.0]))
    # July 2000, lease from mid-1990 -> exactly 10 years used -> 89 left
    assert est.tolist() == pytest.approx([89.0, 89.5])


def test_clean_old_records_use_estimated_lease(raw_1990s, ds_1990s):
    df = clean_resale(raw_1990s, ds_1990s)
    assert (df["remaining_lease_source"] == "estimated").all()
    assert df["remaining_lease_years"].notna().all()
    assert df["date_basis"].iloc[0] == "approval"


def test_clean_standardises_categories(raw_1990s, ds_1990s):
    df = clean_resale(raw_1990s, ds_1990s)
    assert df["flat_type"].tolist() == ["1 ROOM", "MULTI-GENERATION"]
    assert df["flat_model"].iloc[0] == "IMPROVED"


def test_clean_new_records_use_official_lease(raw_2017, ds_2017):
    df = clean_resale(raw_2017, ds_2017)
    assert (df["remaining_lease_source"] == "official").all()
    assert df["remaining_lease_years"].iloc[0] == pytest.approx(61.333, abs=1e-3)
    assert df["resale_price"].iloc[1] == pytest.approx(650000.50)
    assert df["price_per_sqm"].iloc[0] == pytest.approx(232000 / 44, abs=0.01)
    assert df["flat_age_years"].tolist() == [38, 8]


def test_partial_month_flag(raw_2017, ds_2017):
    df = clean_resale(raw_2017, ds_2017, partial_from=pd.Timestamp("2026-12-01"))
    assert df["is_partial_month"].tolist() == [False, True]


def test_partial_month_start():
    from datetime import date
    assert partial_month_start(date(2026, 12, 15)) == pd.Timestamp("2026-12-01")


def test_missing_column_raises(raw_2017, ds_2017):
    with pytest.raises(CleaningError):
        clean_resale(raw_2017.drop(columns=["resale_price"]), ds_2017)


def test_combine_flags_duplicates_and_sorts(raw_2017, raw_2012, ds_2017):
    a = clean_resale(raw_2017, ds_2017)
    b = clean_resale(raw_2012, get_dataset("resale_2012mar_2014"))
    dup = clean_resale(raw_2017.iloc[[0]], ds_2017)
    df = combine([a, b, dup])
    assert df["month"].is_monotonic_increasing
    assert int(df["is_exact_duplicate"].sum()) == 1
    assert len(df) == 4  # duplicates are kept, only flagged


def test_clean_price_index():
    raw = pd.DataFrame({"quarter": ["1990-Q2", "1990-Q1"], "index": ["24.4", "24.3"]})
    df = clean_price_index(raw)
    assert df["quarter_start"].dt.strftime("%Y-%m").tolist() == ["1990-01", "1990-04"]
    assert df["rpi"].tolist() == [24.3, 24.4]


def test_clean_price_index_bad_format():
    with pytest.raises(CleaningError):
        clean_price_index(pd.DataFrame({"quarter": ["1990 Q1"], "index": ["1"]}))
