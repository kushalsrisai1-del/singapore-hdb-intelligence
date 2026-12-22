"""Reusable analysis functions for exploratory data analysis (Milestone 3).

Analytical rules used throughout:
- Use the MEDIAN, not the mean, for prices. A few very expensive flats pull the mean up;
  the median shows the "typical" transaction.
- Exclude partial months (still being registered by HDB) from trends.
  Periods with fewer months than normal are marked as incomplete.
- Compare like with like. Town averages mix different flat sizes, so towns are also
  compared on price per square metre and within a single flat type.
- "Relative price per sqm" = a flat's price per sqm divided by the median for the same
  town, flat type and year. It removes most of the effect of location, flat size class and
  market timing, so the remaining differences (e.g. by storey) are easier to see.
  It is still a correlation, not proof of cause.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hdb import config

MODEL_ERA_START = 2017  # consistent columns, official lease, 3-floor storey bands
DATE_BASIS_CHANGE = pd.Timestamp("2012-03-01")
MIN_GROUP_SIZE = 30  # groups smaller than this are flagged as unreliable

# HDB towns -> URA 2019 planning areas, for maps only. Most names match exactly.
# Two towns span several planning areas; they are mapped approximately (documented).
TOWN_TO_PLANNING_AREAS: dict[str, list[str]] = {
    "KALLANG/WHAMPOA": ["KALLANG", "NOVENA"],
    "CENTRAL AREA": ["OUTRAM", "ROCHOR", "DOWNTOWN CORE"],
}

LEASE_BINS = [0, 50, 60, 70, 80, 90, 100]
LEASE_LABELS = ["<50", "50-60", "60-70", "70-80", "80-90", "90+"]


# ---------------------------------------------------------------- loading and filtering

CATEGORY_COLUMNS = ["town", "flat_type", "flat_model", "storey_range", "remaining_lease_source",
                    "date_basis", "source_dataset"]


def load_resale(processed_dir: Path | None = None, columns: list[str] | None = None
                ) -> pd.DataFrame:
    """All cleaned transactions: the static history file plus the regularly updated file.

    The processed data is stored in two parts so that monthly updates only rewrite the
    smaller recent file (see config.RESALE_SPLIT_YEAR). `columns` loads only those columns
    (saves memory in the web app); the default is every column.
    """
    d = processed_dir or config.PROCESSED_DIR
    paths = [d / config.RESALE_HISTORY_FILE, d / config.RESALE_RECENT_FILE]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{missing[0]} not found. Run `python -m hdb.pipeline` first.")
    df = pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
    for col in CATEGORY_COLUMNS:  # concat of different category sets gives plain text
        if col in df:
            df[col] = df[col].astype(str).astype("category")
    return df


def load_price_index(path: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet(path or config.PROCESSED_DIR / "resale_price_index.parquet")


def complete_months(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows from partial months (still being registered at build time).

    Returns the same object (no copy) when there are no partial rows, which keeps memory
    low in the app where the data is shared between visitors.
    """
    mask = df["is_partial_month"].to_numpy()
    if not mask.any():
        return df
    return df[~mask]


def filter_data(
    df: pd.DataFrame,
    years: tuple[int, int] | None = None,
    towns: list[str] | None = None,
    flat_types: list[str] | None = None,
) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    if years:
        mask &= df["year"].between(years[0], years[1])
    if towns:
        mask &= df["town"].isin(towns)
    if flat_types:
        mask &= df["flat_type"].isin(flat_types)
    return df[mask]


def complete_years(df: pd.DataFrame) -> list[int]:
    """Years with all 12 months present after excluding partial months."""
    months = complete_months(df).groupby("year")["month"].nunique()
    return sorted(int(y) for y in months[months == 12].index)


def latest_complete_year(df: pd.DataFrame) -> int | None:
    years = complete_years(df)
    return years[-1] if years else None


def storey_label(storey_range: str) -> str:
    """'01 TO 03' -> '1–3' (shorter chart labels)."""
    lo, _, hi = str(storey_range).partition(" TO ")
    try:
        return f"{int(lo)}–{int(hi)}"
    except ValueError:
        return str(storey_range)


# ---------------------------------------------------------------- trends

_PERIOD_MONTHS = {"Y": 12, "Q": 3, "M": 1}


def price_trend(df: pd.DataFrame, freq: str = "Y", by: str | None = None) -> pd.DataFrame:
    """Median price and price per sqm per period (Y, Q or M), optionally per group.

    `months_covered` and `is_complete` show whether a period has its full set of months
    (e.g. 2026 Q4 without December is incomplete).
    """
    if freq not in _PERIOD_MONTHS:
        raise ValueError("freq must be 'Y', 'Q' or 'M'")
    data = complete_months(df)
    # Group by a separate period Series instead of adding a column: avoids copying the
    # whole table on every call (important for memory in the shared web app).
    period = data["month"].dt.to_period(freq).rename("period")
    keys = [period] + ([data[by]] if by else [])
    out = (
        data[["resale_price", "price_per_sqm", "month"]].groupby(keys, observed=True)
        .agg(transactions=("resale_price", "size"),
             median_price=("resale_price", "median"),
             median_psm=("price_per_sqm", "median"),
             months_covered=("month", "nunique"))
        .reset_index()
    )
    out["is_complete"] = out["months_covered"] == _PERIOD_MONTHS[freq]
    out["period_start"] = out["period"].dt.start_time
    out["period"] = out["period"].astype(str)
    return out


def add_yoy(trend: pd.DataFrame, value: str = "median_price", by: str | None = None,
            periods: int = 1) -> pd.DataFrame:
    """Percentage change versus `periods` rows earlier (1 for yearly, 4 for quarterly)."""
    out = trend.copy()
    grouped = out.groupby(by, observed=True)[value] if by else out[value]
    out[f"{value}_change_pct"] = grouped.pct_change(periods) * 100
    return out


def quarterly_vs_index(df: pd.DataFrame, rpi: pd.DataFrame, start_year: int = 2009
                       ) -> pd.DataFrame:
    """Quarterly median price per sqm next to HDB's official Resale Price Index.

    Both are rebased to 100 in the first quarter shown, so their shapes can be compared.
    """
    q = price_trend(filter_data(df, years=(start_year, 9999)), "Q")
    q["year"] = q["period_start"].dt.year
    q["quarter"] = q["period_start"].dt.quarter
    out = q.merge(rpi[["year", "quarter", "rpi"]], on=["year", "quarter"], how="left")
    out["psm_rebased"] = out["median_psm"] / out["median_psm"].iloc[0] * 100
    first_rpi = out["rpi"].dropna().iloc[0] if out["rpi"].notna().any() else np.nan
    out["rpi_rebased"] = out["rpi"] / first_rpi * 100
    return out


# ---------------------------------------------------------------- group comparisons

def group_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Transactions, median price, median price per sqm, middle-50% range, per group."""
    data = complete_months(df)
    out = (
        data.groupby(by, observed=True)
        .agg(transactions=("resale_price", "size"),
             median_price=("resale_price", "median"),
             p25_price=("resale_price", lambda s: s.quantile(0.25)),
             p75_price=("resale_price", lambda s: s.quantile(0.75)),
             median_psm=("price_per_sqm", "median"),
             median_floor_area=("floor_area_sqm", "median"),
             median_remaining_lease=("remaining_lease_years", "median"))
        .reset_index()
    )
    out["low_sample"] = out["transactions"] < MIN_GROUP_SIZE
    return out.sort_values("median_psm", ascending=False).reset_index(drop=True)


def town_growth(df: pd.DataFrame, start_year: int, end_year: int,
                value: str = "price_per_sqm") -> pd.DataFrame:
    """Change in median price per sqm per town between two full years."""
    data = complete_months(df)
    med = (
        data[data["year"].isin([start_year, end_year])]
        .groupby(["town", "year"], observed=True)[value].median()
        .unstack("year")
    )
    med = med.dropna()
    out = pd.DataFrame({
        "town": med.index.astype(str),
        f"median_{start_year}": med[start_year].values,
        f"median_{end_year}": med[end_year].values,
    })
    out["change_pct"] = (out[f"median_{end_year}"] / out[f"median_{start_year}"] - 1) * 100
    return out.sort_values("change_pct", ascending=False).reset_index(drop=True)


def flat_type_mix(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each flat type in each year's transactions (rows sum to 1)."""
    data = complete_months(df)
    return pd.crosstab(data["year"], data["flat_type"], normalize="index")


# ---------------------------------------------------------------- relationships

def add_relative_psm(df: pd.DataFrame) -> pd.DataFrame:
    """Add `relative_psm` = price per sqm / median of the same town, flat type and year."""
    group_median = df.groupby(["town", "flat_type", "year"], observed=True)[
        "price_per_sqm"].transform("median")
    return df.assign(relative_psm=df["price_per_sqm"] / group_median)


def premium_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Median relative price per sqm per group of `col`, as a % premium vs the group median."""
    data = add_relative_psm(complete_months(df))
    out = (
        data.groupby(col, observed=True)
        .agg(transactions=("relative_psm", "size"),
             median_relative_psm=("relative_psm", "median"),
             median_psm=("price_per_sqm", "median"))
        .reset_index()
    )
    out["premium_pct"] = (out["median_relative_psm"] - 1) * 100
    out["low_sample"] = out["transactions"] < MIN_GROUP_SIZE
    return out


def add_lease_band(df: pd.DataFrame) -> pd.DataFrame:
    band = pd.cut(df["remaining_lease_years"], LEASE_BINS, labels=LEASE_LABELS, right=False)
    return df.assign(lease_band=band)


def correlations(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Spearman rank correlation matrix.

    Spearman is used because relationships here are often curved, not straight lines,
    and it is less affected by extreme prices.
    """
    return complete_months(df)[columns].astype(float).corr(method="spearman")


def correlation_table(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    data = complete_months(df)
    rows = []
    for a, b in pairs:
        x, y = data[a].astype(float), data[b].astype(float)
        rows.append({"variable": a, "target": b,
                     "pearson": x.corr(y), "spearman": x.corr(y, method="spearman")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- data quality

def robust_outliers(df: pd.DataFrame, threshold: float = 5.0) -> pd.DataFrame:
    """Flag prices far from typical for the same flat type and year.

    Uses a robust z-score on log price: (log price - median) / (1.4826 x MAD).
    MAD (median absolute deviation) is not distorted by the outliers themselves.
    Rows are flagged for review only, never deleted automatically.
    """
    lp = np.log(df["resale_price"])
    g = lp.groupby([df["flat_type"], df["year"]], observed=True)
    med = g.transform("median")
    mad = (lp - med).abs().groupby([df["flat_type"], df["year"]], observed=True).transform(
        "median")
    z = (lp - med) / (1.4826 * mad.replace(0, np.nan))
    return df.assign(robust_z=z)[z.abs() > threshold]


def date_basis_boundary(df: pd.DataFrame, months_each_side: int = 6) -> pd.DataFrame:
    """Monthly volume and median price around the March 2012 change of date definition."""
    lo = DATE_BASIS_CHANGE - pd.DateOffset(months=months_each_side)
    hi = DATE_BASIS_CHANGE + pd.DateOffset(months=months_each_side - 1)
    data = df[df["month"].between(lo, hi)]
    out = (
        data.groupby("month")
        .agg(transactions=("resale_price", "size"), median_price=("resale_price", "median"),
             date_basis=("date_basis", "first"))
        .reset_index()
    )
    out["date_basis"] = out["date_basis"].astype(str)
    return out


def lease_inconsistencies(df: pd.DataFrame, max_gap_years: float = 2.0) -> pd.DataFrame:
    """Rows where HDB's official remaining lease disagrees with the lease start year."""
    official = df[df["remaining_lease_source"] == "official"]
    gap = (official["remaining_lease_estimate_years"] - official["remaining_lease_years"]).abs()
    return official[gap > max_gap_years]


# ---------------------------------------------------------------- maps

def planning_area_values(town_values: pd.DataFrame, value: str) -> pd.DataFrame:
    """Expand town-level values to planning-area rows for a choropleth map."""
    rows = []
    for _, r in town_values.iterrows():
        town = str(r["town"])
        for area in TOWN_TO_PLANNING_AREAS.get(town, [town]):
            rows.append({"planning_area": area, "town": town, value: r[value],
                         "transactions": r.get("transactions")})
    return pd.DataFrame(rows)
