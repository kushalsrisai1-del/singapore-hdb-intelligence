"""Clean and standardise the five resale datasets into one consistent table.

Main steps:
- Read every column as text first, then convert types explicitly (no silent guessing).
- Standardise category spellings (e.g. "MULTI GENERATION" -> "MULTI-GENERATION",
  flat models to upper case) so the same thing is never counted as two categories.
- Turn "storey_range" text (e.g. "07 TO 09") into numbers.
- Remaining lease: use HDB's official value when the dataset has one (2015 onwards).
  For older records, estimate it from the transaction month and lease start year.
  The column `remaining_lease_source` says which one each row uses.
- Add tracking columns: source dataset, date basis (approval vs registration date),
  partial-month flag and duplicate flag.
"""

from __future__ import annotations

import logging
import re
from datetime import date

import numpy as np
import pandas as pd

from hdb.config import HDB_LEASE_YEARS, Dataset

log = logging.getLogger(__name__)

RAW_COLUMNS = [
    "month", "town", "flat_type", "block", "street_name", "storey_range",
    "floor_area_sqm", "flat_model", "lease_commence_date", "resale_price",
]
OPTIONAL_RAW_COLUMNS = ["remaining_lease"]

# Assumed point in the lease start year when the lease began (0.5 = 1 July). See
# estimate_remaining_lease for how this was checked.
LEASE_START_YEAR_FRACTION = 0.5

FLAT_TYPE_FIXES ={"MULTI GENERATION": "MULTI-GENERATION"}

_STOREY_RE = re.compile(r"^\s*(\d+)\s+TO\s+(\d+)\s*$", re.IGNORECASE)
_LEASE_TEXT_RE = re.compile(
    r"^\s*(\d+)\s*years?(?:\s+(\d+)\s*months?)?\s*$", re.IGNORECASE
)
_LEASE_NUMBER_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")


class CleaningError(ValueError):
    """Raised when raw data does not have the expected structure."""


# ---------------------------------------------------------------- field parsers

def parse_storey_range(values: pd.Series) -> pd.DataFrame:
    """'07 TO 09' -> lower=7, upper=9, mid=8. Unparseable values become NaN."""
    parts = values.astype("string").str.extract(_STOREY_RE)
    lower = pd.to_numeric(parts[0], errors="coerce")
    upper = pd.to_numeric(parts[1], errors="coerce")
    return pd.DataFrame(
        {"storey_lower": lower, "storey_upper": upper, "storey_mid": (lower + upper) / 2},
        index=values.index,
    )


def parse_remaining_lease(value: object) -> float:
    """Convert HDB's official remaining lease text to years (float).

    Handles both formats used by HDB:
    - 2015-2016: whole years, e.g. "70"
    - 2017 onwards: "61 years 04 months", "63 years", "62 years 01 month"
    Returns NaN for missing or unrecognised values.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return np.nan
    text = str(value)
    m = _LEASE_TEXT_RE.match(text)
    if m:
        years = int(m.group(1))
        months = int(m.group(2)) if m.group(2) else 0
        return years + months / 12
    m = _LEASE_NUMBER_RE.match(text)
    if m:
        return float(m.group(1))
    return np.nan


def estimate_remaining_lease(
    transaction_month: pd.Series, lease_commence_year: pd.Series
) -> pd.Series:
    """Estimate remaining lease (years) for records without an official value.

    Only the lease start *year* is published, so we assume the lease started mid-year
    (LEASE_START_YEAR_FRACTION). This was checked against HDB's official values for
    2017 onwards: a January assumption was biased by about -0.5 years, mid-year removes
    that bias. Individual estimates can still be off by up to about half a year.
    """
    elapsed = (
        transaction_month.dt.year
        + (transaction_month.dt.month - 1) / 12
        - (lease_commence_year + LEASE_START_YEAR_FRACTION)
    )
    return HDB_LEASE_YEARS - elapsed


# ---------------------------------------------------------------- main cleaning

def check_raw_columns(df: pd.DataFrame, source: str) -> None:
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise CleaningError(f"{source}: missing expected columns {missing}")
    unexpected = set(df.columns) - set(RAW_COLUMNS) - set(OPTIONAL_RAW_COLUMNS)
    if unexpected:
        log.warning("%s: ignoring unexpected columns %s", source, sorted(unexpected))


def clean_resale(
    raw: pd.DataFrame, ds: Dataset, partial_from: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Clean one raw resale dataset (all columns read as text)."""
    check_raw_columns(raw, ds.key)
    df = pd.DataFrame(index=raw.index)

    df["month"] = pd.to_datetime(raw["month"].str.strip(), format="%Y-%m", errors="coerce")
    df["year"] = df["month"].dt.year.astype("Int64")
    df["month_num"] = df["month"].dt.month.astype("Int64")

    df["town"] = raw["town"].str.strip().str.upper()
    df["flat_type"] = raw["flat_type"].str.strip().str.upper().replace(FLAT_TYPE_FIXES)
    df["block"] = raw["block"].str.strip().str.upper()
    df["street_name"] = raw["street_name"].str.strip().str.upper()
    df["flat_model"] = raw["flat_model"].str.strip().str.upper()

    df["storey_range"] = raw["storey_range"].str.strip().str.upper()
    df = df.join(parse_storey_range(df["storey_range"]))

    df["floor_area_sqm"] = pd.to_numeric(raw["floor_area_sqm"], errors="coerce")
    df["lease_commence_year"] = pd.to_numeric(
        raw["lease_commence_date"], errors="coerce"
    ).astype("Int64")
    df["resale_price"] = pd.to_numeric(raw["resale_price"], errors="coerce")

    # Remaining lease: official where available, otherwise an estimate.
    estimate = estimate_remaining_lease(df["month"], df["lease_commence_year"].astype(float))
    if "remaining_lease" in raw.columns:
        official = raw["remaining_lease"].map(parse_remaining_lease).astype(float)
    else:
        official = pd.Series(np.nan, index=raw.index)
    df["remaining_lease_years"] = official.where(official.notna(), estimate).round(3)
    df["remaining_lease_source"] = np.where(official.notna(), "official", "estimated")
    df["remaining_lease_estimate_years"] = estimate.round(3)

    df["flat_age_years"] = (df["year"] - df["lease_commence_year"]).astype("Int64")
    df["price_per_sqm"] = (df["resale_price"] / df["floor_area_sqm"]).round(2)

    df["date_basis"] = ds.date_basis
    df["source_dataset"] = ds.key
    if partial_from is not None:
        df["is_partial_month"] = df["month"] >= partial_from
    else:
        df["is_partial_month"] = False

    if "remaining_lease" in raw.columns:
        bad_lease = official.isna() & raw["remaining_lease"].notna()
        if bad_lease.any():
            log.warning("%s: %d remaining_lease values could not be parsed; estimated instead",
                        ds.key, int(bad_lease.sum()))
    return df


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack cleaned datasets, sort by date, flag exact duplicates, set compact dtypes.

    Exact duplicate rows are kept: two identical flats in the same block can sell in
    the same month for the same price, so a duplicate is not proof of an error.
    They are flagged so later steps can decide what to do.
    """
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["month", "town", "block", "street_name"], kind="stable")
    df = df.reset_index(drop=True)
    key_cols = [
        "month", "town", "flat_type", "block", "street_name", "storey_range",
        "floor_area_sqm", "flat_model", "lease_commence_year", "resale_price",
    ]
    df["is_exact_duplicate"] = df.duplicated(subset=key_cols, keep="first")
    for col in ["town", "flat_type", "flat_model", "storey_range", "remaining_lease_source",
                "date_basis", "source_dataset"]:
        df[col] = df[col].astype("category")
    for col in ["block", "street_name"]:
        df[col] = df[col].astype("string")
    return df


def partial_month_start(today: date | None = None) -> pd.Timestamp:
    """Months on or after the current month are still being filled in by HDB."""
    today = today or date.today()
    return pd.Timestamp(year=today.year, month=today.month, day=1)


def clean_price_index(raw: pd.DataFrame) -> pd.DataFrame:
    """'2026-Q3', '202.5' -> quarter start date, year, quarter number, index value."""
    if not {"quarter", "index"} <= set(raw.columns):
        raise CleaningError("resale_price_index: expected columns 'quarter' and 'index'")
    parts = raw["quarter"].str.strip().str.extract(r"^(\d{4})-Q([1-4])$")
    if parts.isna().any().any():
        raise CleaningError("resale_price_index: unrecognised quarter format")
    df = pd.DataFrame({
        "year": parts[0].astype(int),
        "quarter": parts[1].astype(int),
        "rpi": pd.to_numeric(raw["index"], errors="raise"),
    })
    df["quarter_start"] = pd.to_datetime(
        df["year"].astype(str) + "-" + ((df["quarter"] - 1) * 3 + 1).astype(str) + "-01"
    )
    return df.sort_values("quarter_start").reset_index(drop=True)
