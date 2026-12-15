"""Data quality checks for the cleaned resale table.

Two kinds of check:
- Errors: the data is unusable (missing values in key fields, impossible values,
  unknown flat types). The pipeline stops, so bad data never reaches analysis or models.
- Warnings: unusual but possible values (very large flats, exact duplicates).
  They are counted and written to the quality report for review, not removed.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "month", "year", "month_num", "town", "flat_type", "block", "street_name",
    "storey_range", "storey_lower", "storey_upper", "storey_mid", "floor_area_sqm",
    "flat_model", "lease_commence_year", "remaining_lease_years", "remaining_lease_source",
    "flat_age_years", "resale_price", "price_per_sqm", "date_basis", "source_dataset",
    "is_partial_month", "is_exact_duplicate",
]
NOT_NULL_COLUMNS = [
    "month", "town", "flat_type", "block", "street_name", "storey_lower", "storey_upper",
    "floor_area_sqm", "flat_model", "lease_commence_year", "remaining_lease_years",
    "resale_price",
]
ALLOWED_FLAT_TYPES = {
    "1 ROOM", "2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE", "MULTI-GENERATION",
}

# Plausibility ranges for warnings (not errors). Chosen generously around known HDB sizes.
FLOOR_AREA_RANGE = (25, 300)
PRICE_RANGE = (5_000, 2_000_000)


class ValidationError(ValueError):
    """Raised when the cleaned data fails a hard quality rule."""


def _count(mask: pd.Series) -> int:
    return int(mask.fillna(False).sum())


def validate_resale(df: pd.DataFrame, today: pd.Timestamp | None = None) -> dict[str, Any]:
    """Run all checks. Raises ValidationError on errors; returns a report dict otherwise."""
    today = today or pd.Timestamp.today().normalize()
    errors: list[str] = []
    warnings: dict[str, int] = {}

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(f"Missing columns: {missing}")

    nulls = {c: int(df[c].isna().sum()) for c in NOT_NULL_COLUMNS if df[c].isna().any()}
    if nulls:
        errors.append(f"Missing values in key columns: {nulls}")

    checks = {
        "resale_price must be > 0": df["resale_price"] <= 0,
        "floor_area_sqm must be > 0": df["floor_area_sqm"] <= 0,
        "storey_lower must be <= storey_upper": df["storey_lower"] > df["storey_upper"],
        "month must not be in the future": df["month"] > today,
    }
    for rule, mask in checks.items():
        n = _count(mask)
        if n:
            errors.append(f"{rule}: {n} rows")

    unknown_types = set(df["flat_type"].dropna().unique()) - ALLOWED_FLAT_TYPES
    if unknown_types:
        errors.append(f"Unknown flat types: {sorted(unknown_types)}")

    if errors:
        for e in errors:
            log.error("Validation error: %s", e)
        raise ValidationError("; ".join(errors))

    lo, hi = FLOOR_AREA_RANGE
    warnings["floor_area_outside_25_300_sqm"] = _count(
        (df["floor_area_sqm"] < lo) | (df["floor_area_sqm"] > hi))
    lo, hi = PRICE_RANGE
    warnings["price_outside_5k_2m"] = _count((df["resale_price"] < lo) | (df["resale_price"] > hi))
    warnings["remaining_lease_outside_0_99"] = _count(
        (df["remaining_lease_years"] < 0) | (df["remaining_lease_years"] > 99))
    warnings["sold_before_lease_start"] = _count(df["year"] < df["lease_commence_year"])
    warnings["exact_duplicate_rows"] = _count(df["is_exact_duplicate"])
    if "remaining_lease_estimate_years" in df.columns:
        official = df["remaining_lease_source"] == "official"
        gap = (df["remaining_lease_estimate_years"] - df["remaining_lease_years"]).abs()
        warnings["official_lease_differs_from_estimate_over_2_years"] = _count(official & (gap > 2))
    for name, n in warnings.items():
        if n:
            log.warning("Validation warning: %s = %d rows", name, n)

    report = {
        "rows": int(len(df)),
        "errors": [],
        "warnings": warnings,
        "coverage": coverage_summary(df),
        "remaining_lease": lease_summary(df),
        "categories": {
            "towns": sorted(map(str, df["town"].dropna().unique())),
            "flat_types": sorted(map(str, df["flat_type"].dropna().unique())),
            "flat_models": sorted(map(str, df["flat_model"].dropna().unique())),
        },
    }
    log.info("Validation passed: %d rows, %d warning types with rows",
             len(df), sum(1 for n in warnings.values() if n))
    return report


def coverage_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Rows and months covered: overall, per source dataset and per year."""
    months = df["month"].dt.to_period("M")
    full_range = pd.period_range(months.min(), months.max(), freq="M")
    present = set(months.unique())
    missing_months = [str(p) for p in full_range if p not in present]

    per_year = (
        df.assign(_m=months)
        .groupby("year", observed=True)
        .agg(rows=("resale_price", "size"), months=("_m", "nunique"),
             first_month=("_m", "min"), last_month=("_m", "max"))
    )
    per_source = (
        df.assign(_m=months)
        .groupby("source_dataset", observed=True)
        .agg(rows=("resale_price", "size"), first_month=("_m", "min"),
             last_month=("_m", "max"), date_basis=("date_basis", "first"))
    )
    partial = df.loc[df["is_partial_month"], "month"].dt.to_period("M")
    return {
        "first_month": str(months.min()),
        "last_month": str(months.max()),
        "missing_months": missing_months,
        "partial_months": sorted({str(p) for p in partial}),
        "partial_month_rows": int(df["is_partial_month"].sum()),
        "per_year": {
            int(y): {"rows": int(r.rows), "months": int(r.months),
                     "first_month": str(r.first_month), "last_month": str(r.last_month)}
            for y, r in per_year.iterrows()
        },
        "per_source": {
            str(s): {"rows": int(r.rows), "first_month": str(r.first_month),
                     "last_month": str(r.last_month), "date_basis": str(r.date_basis)}
            for s, r in per_source.iterrows()
        },
    }


def lease_summary(df: pd.DataFrame) -> dict[str, Any]:
    """How many rows use official vs estimated lease, and how accurate the estimate is.

    Accuracy is measured on rows that have both (2015 onwards), so we know how much to
    trust the estimate for older rows.
    """
    source_counts = df["remaining_lease_source"].value_counts().to_dict()
    both = df[df["remaining_lease_source"] == "official"]
    out: dict[str, Any] = {"rows_by_source": {str(k): int(v) for k, v in source_counts.items()}}
    comparison = {}
    for source, grp in both.groupby("source_dataset", observed=True):
        diff = grp["remaining_lease_estimate_years"] - grp["remaining_lease_years"]
        comparison[str(source)] = {
            "rows_compared": int(len(grp)),
            "mean_difference": round(float(diff.mean()), 3),
            "mean_absolute_difference": round(float(diff.abs().mean()), 3),
            "p95_absolute_difference": round(float(diff.abs().quantile(0.95)), 3),
            "max_absolute_difference": round(float(diff.abs().max()), 3),
            "rows_differing_over_2_years": int((diff.abs() > 2).sum()),
        }
    if comparison:
        out["estimate_vs_official_years"] = comparison
    return out
