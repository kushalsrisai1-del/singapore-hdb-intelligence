import pandas as pd
import pytest

from hdb.clean import clean_resale, combine
from hdb.config import get_dataset
from hdb.validate import ValidationError, validate_resale

TODAY = pd.Timestamp("2026-12-15")


@pytest.fixture
def clean_df(raw_1990s, raw_2017, ds_1990s, ds_2017):
    return combine([
        clean_resale(raw_1990s, ds_1990s),
        clean_resale(raw_2017, ds_2017, partial_from=pd.Timestamp("2026-12-01")),
    ])


def test_valid_data_passes(clean_df):
    report = validate_resale(clean_df, today=TODAY)
    assert report["rows"] == 4
    cov = report["coverage"]
    assert cov["first_month"] == "1990-01"
    assert cov["last_month"] == "2026-12"
    assert cov["partial_months"] == ["2026-12"]
    assert report["remaining_lease"]["rows_by_source"] == {"estimated": 2, "official": 2}


def test_negative_price_fails(clean_df):
    clean_df.loc[0, "resale_price"] = -1
    with pytest.raises(ValidationError, match="resale_price"):
        validate_resale(clean_df, today=TODAY)


def test_missing_key_value_fails(clean_df):
    clean_df.loc[0, "floor_area_sqm"] = None
    with pytest.raises(ValidationError, match="Missing values"):
        validate_resale(clean_df, today=TODAY)


def test_unknown_flat_type_fails(clean_df):
    clean_df["flat_type"] = clean_df["flat_type"].astype(str)
    clean_df.loc[0, "flat_type"] = "PENTHOUSE"
    with pytest.raises(ValidationError, match="Unknown flat types"):
        validate_resale(clean_df, today=TODAY)


def test_future_month_fails(clean_df):
    with pytest.raises(ValidationError, match="future"):
        validate_resale(clean_df, today=pd.Timestamp("2020-01-01"))


def test_unusual_values_are_warnings_not_errors(clean_df):
    clean_df.loc[0, "floor_area_sqm"] = 400
    report = validate_resale(clean_df, today=TODAY)
    assert report["warnings"]["floor_area_outside_25_300_sqm"] == 1


def test_missing_column_fails(clean_df):
    with pytest.raises(ValidationError, match="Missing columns"):
        validate_resale(clean_df.drop(columns=["town"]), today=TODAY)


def test_dataset_registry_has_five_resale_files():
    keys = [get_dataset(k).key for k in (
        "resale_1990_1999", "resale_2000_2012feb", "resale_2012mar_2014",
        "resale_2015_2016", "resale_2017_onwards")]
    assert len(set(keys)) == 5
