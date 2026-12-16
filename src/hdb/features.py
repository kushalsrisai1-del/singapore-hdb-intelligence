"""Model data preparation: period filter, time features, lagged price index, splits.

Leakage rules enforced here:
- Only 2017 onwards and complete months (the partial month is never used).
- No feature is derived from the price itself (price per sqm is NOT a feature).
- The HDB Resale Price Index is only used with a lag: a sale in quarter Q uses the index
  of quarter Q-1 (or Q-2). The index for quarter Q is published after Q ends, so it was
  not known when a sale in Q happened.
"""

from __future__ import annotations

import pandas as pd

MODEL_START_YEAR = 2017
TRAIN_YEARS = (2017, 2024)
VALIDATION_YEAR = 2025
TEST_YEAR = 2026

TARGET = "resale_price"
CATEGORICAL = ["town", "flat_type", "flat_model"]
NUMERIC = ["floor_area_sqm", "storey_mid", "remaining_lease_years", "lease_commence_year",
           "time_index", "rpi_lag1", "rpi_lag2"]


def add_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """Months since January 2017 (0, 1, 2, ...): lets models learn the market trend."""
    t = (df["month"].dt.year - MODEL_START_YEAR) * 12 + df["month"].dt.month - 1
    return df.assign(time_index=t.astype(int))


def add_rpi_lag(df: pd.DataFrame, rpi: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Add `rpi_lag{lag}`: the official index from `lag` quarters before the sale's quarter."""
    if lag < 1:
        raise ValueError("lag must be >= 1: the current quarter's index is not yet published")
    index_by_quarter = pd.Series(
        rpi["rpi"].values,
        index=pd.PeriodIndex.from_fields(year=rpi["year"], quarter=rpi["quarter"], freq="Q"),
    )
    source_quarter = df["month"].dt.to_period("Q") - lag
    values = source_quarter.map(index_by_quarter)
    return df.assign(**{f"rpi_lag{lag}": values.astype(float)})


def prepare_model_data(df: pd.DataFrame, rpi: pd.DataFrame) -> pd.DataFrame:
    """Rows and columns used for modelling. Raises if a lagged index value is missing."""
    data = df[(df["year"] >= MODEL_START_YEAR) & (~df["is_partial_month"])].copy()
    data = add_time_index(data)
    data = add_rpi_lag(data, rpi, 1)
    data = add_rpi_lag(data, rpi, 2)
    missing = data[["rpi_lag1", "rpi_lag2"]].isna().sum()
    if missing.any():
        raise ValueError(f"Missing lagged index values: {missing.to_dict()}")
    for col in CATEGORICAL:
        data[col] = data[col].astype(str)
    for col in ["storey_mid", "lease_commence_year", "floor_area_sqm", "remaining_lease_years"]:
        data[col] = data[col].astype(float)
    keep = ["month", "year", *CATEGORICAL, *NUMERIC, "block", "street_name", "storey_range",
            "is_exact_duplicate", TARGET]
    return data[keep].reset_index(drop=True)


def split(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Time-based split: past -> train, next year -> validation, latest -> test."""
    parts = {
        "train": data[data["year"].between(*TRAIN_YEARS)],
        "validation": data[data["year"] == VALIDATION_YEAR],
        "test": data[data["year"] == TEST_YEAR],
    }
    if not parts["train"]["month"].max() < parts["validation"]["month"].min() \
            <= parts["validation"]["month"].max() < parts["test"]["month"].min():
        raise ValueError("Splits overlap in time")
    return {k: v.reset_index(drop=True) for k, v in parts.items()}
