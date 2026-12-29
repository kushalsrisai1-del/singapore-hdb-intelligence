"""Small summary files, so that light pages never load the full sales table.

Usage (from the project root):
    python -m hdb.summaries     # rebuild from the processed data already on disk (no download)

`hdb.pipeline` builds the same files as part of every data build, so the monthly update
validates, publishes and rolls them back together with the sales data.

Rules, the same as elsewhere in the project: medians, and partial months are left out.

| File | One row per |
|---|---|
| summary_affordability.parquet | town, flat type and $5,000 price band (last 12 months) |
| summary_lease.parquet         | flat type (or ALL) and remaining-lease band (2017 onwards) |
| summary_million.parquet       | month and town, from the first year with a million-dollar sale |
| summary_monthly.parquet       | month and flat type (or ALL), 2017 onwards |
| summary_yearly.parquet        | year, town and flat type, all years (front page trend) |
| summary_recent.parquet        | sale in the last 12 months (similar and recent sales) |
| summary_form.parquet          | choice or default in the estimate form (from 2017-2025) |
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hdb import config, eda
from hdb import features as F
from hdb.logging_utils import setup_logging
from hdb.validate import ValidationError

log = logging.getLogger("hdb.summaries")

AFFORDABILITY, LEASE, MILLION, MONTHLY = "affordability", "lease", "million", "monthly"
YEARLY, RECENT, FORM = "yearly", "recent", "form"
FILES = {name: f"summary_{name}.parquet"
         for name in (AFFORDABILITY, LEASE, MILLION, MONTHLY, YEARLY, RECENT, FORM)}

ALL = "ALL"
BAND_SIZE = 5_000          # budgets move in the same steps, so every count is exact
WINDOW_MONTHS = 12         # "recent sales" on the Affordability page
MILLION_PRICE = 1_000_000  # "million-dollar" means $1,000,000 or more

# Lower edges of the remaining-lease bands. The last band (90 or more years) is the reference.
LEASE_EDGES = [0, 50, 55, 60, 65, 70, 75, 80, 85, 90, np.inf]
LEASE_BANDS = ["Under 50", "50–54", "55–59", "60–64", "65–69", "70–74", "75–79", "80–84",
               "85–89", "90+"]
LEASE_REFERENCE = LEASE_BANDS[-1]


# ---------------------------------------------------------------- building

def recent_window(df: pd.DataFrame, months: int = WINDOW_MONTHS) -> pd.DataFrame:
    """Sales in the last `months` complete months."""
    d = eda.complete_months(df)
    if d.empty:
        return d
    return d[d["month"] > d["month"].max() - pd.DateOffset(months=months)]


def build_affordability(df: pd.DataFrame) -> pd.DataFrame:
    """Sales counted in price bands. `price_band` is the band's top price, so the sales at or
    below a budget (a multiple of BAND_SIZE) are exactly the bands up to that budget."""
    d = recent_window(df)
    keys = [d["town"].astype(str), d["flat_type"].astype(str)]
    price = d["resale_price"].astype(float)
    band = (np.ceil(price / BAND_SIZE) * BAND_SIZE).astype("int64").rename("price_band")
    out = price.groupby([*keys, band]).size().rename("sales").reset_index()
    groups = price.groupby(keys).agg(group_sales="size", median_price="median").reset_index()
    return out.merge(groups, on=["town", "flat_type"], how="left")


def lease_differences(df: pd.DataFrame) -> pd.DataFrame:
    """Price per sqm in each lease band compared with flats that have 90+ years left.

    A least-squares fit on log price per sqm. Each sale is compared only with sales in the
    same town, flat type and quarter (this removes location and market changes), and the fit
    also allows for floor level and floor area. It compares different flats, so it shows a
    pattern, not what will happen to one flat. A band is left empty when it, or the reference
    band, has fewer than eda.MIN_GROUP_SIZE sales.
    """
    band = pd.cut(df["remaining_lease_years"].astype(float), LEASE_EDGES, labels=LEASE_BANDS,
                  right=False)
    counts = band.value_counts().reindex(LEASE_BANDS, fill_value=0)
    diff = pd.Series(np.nan, index=LEASE_BANDS)
    enough = [b for b in LEASE_BANDS if counts[b] >= eda.MIN_GROUP_SIZE]
    if LEASE_REFERENCE in enough:
        keep = band.isin(enough).to_numpy()
        d, b = df[keep], band[keep]
        bands = [x for x in enough if x != LEASE_REFERENCE]
        x = pd.DataFrame({name: (b == name).to_numpy(dtype=float) for name in bands})
        x["floor"] = d["storey_mid"].to_numpy(dtype=float)
        x["log_area"] = np.log(d["floor_area_sqm"].to_numpy(dtype=float))
        y = pd.Series(np.log(d["price_per_sqm"].to_numpy(dtype=float)))
        group = d.groupby(["town", "flat_type", d["month"].dt.to_period("Q")],
                          observed=True).ngroup().to_numpy()
        x = x - x.groupby(group).transform("mean")
        y = y - y.groupby(group).transform("mean")
        coef = np.linalg.lstsq(x.to_numpy(), y.to_numpy(), rcond=None)[0]
        diff[LEASE_REFERENCE] = 0.0
        diff[bands] = (np.exp(coef[:len(bands)]) - 1) * 100
    return pd.DataFrame({"lease_band": LEASE_BANDS, "sales": counts.to_numpy(dtype="int64"),
                         "difference_pct": diff.to_numpy(dtype=float).round(4)})


def build_lease(df: pd.DataFrame) -> pd.DataFrame:
    d = eda.complete_months(df)
    d = d[(d["year"] >= eda.MODEL_ERA_START) & d["remaining_lease_years"].notna()]
    parts = [lease_differences(d).assign(flat_type=ALL)]
    for flat_type in sorted(d["flat_type"].astype(str).unique()):
        parts.append(lease_differences(d[d["flat_type"] == flat_type]).assign(
            flat_type=flat_type))
    out = pd.concat(parts, ignore_index=True)
    return out[["flat_type", "lease_band", "sales", "difference_pct"]]


def build_million(df: pd.DataFrame) -> pd.DataFrame:
    d = eda.complete_months(df)
    is_million = d["resale_price"] >= MILLION_PRICE
    first_year = d.loc[is_million, "year"].min() if is_million.any() else np.inf
    keep = d["year"] >= first_year
    d, is_million = d[keep], is_million[keep]
    return (is_million.groupby([d["month"], d["town"].astype(str)])
            .agg(million_sales="sum", total_sales="size").astype("int64").reset_index())


def build_monthly(df: pd.DataFrame) -> pd.DataFrame:
    d = eda.complete_months(df)
    d = d[d["year"] >= eda.MODEL_ERA_START]
    price = d["resale_price"].astype(float)
    how = dict(sales="size", median_price="median")
    total = price.groupby(d["month"]).agg(**how).reset_index().assign(flat_type=ALL)
    types = price.groupby([d["month"], d["flat_type"].astype(str)]).agg(**how).reset_index()
    out = pd.concat([total, types], ignore_index=True)
    return out.sort_values(["month", "flat_type"], ignore_index=True)[
        ["month", "flat_type", "sales", "median_price"]]


def build_yearly(df: pd.DataFrame) -> pd.DataFrame:
    """Median price and number of sales per year for each town and flat type."""
    d = eda.complete_months(df)
    keys = [d["year"].astype("int64"), d["town"].astype(str), d["flat_type"].astype(str)]
    return (d["resale_price"].astype(float).groupby(keys)
            .agg(transactions="size", median_price="median").reset_index())


RECENT_COLUMNS = ["month", "town", "flat_type", "block", "street_name", "storey_range",
                  "floor_area_sqm", "flat_model", "lease_commence_year", "resale_price"]


def build_recent(df: pd.DataFrame) -> pd.DataFrame:
    """The sales themselves for the last 12 months, in the order of the sales table."""
    d = recent_window(df)[RECENT_COLUMNS].reset_index(drop=True)
    for col in ("floor_area_sqm", "lease_commence_year"):
        d[col] = d[col].astype(float)
    for col in ("town", "flat_type", "block", "street_name", "storey_range", "flat_model"):
        d[col] = d[col].astype(str).astype("category")
    return d


def build_form(df: pd.DataFrame) -> pd.DataFrame:
    """Choices and defaults of the estimate form, from the years the estimator learned from.

    One row per `kind`: "design" (sales of a flat type and design), "size" (5%, 50% and 95%
    points of the size), "lease" (median year the lease began) and "storey" (floor ranges).
    """
    d = eda.complete_months(df)
    d = d[(d["year"] >= F.MODEL_START_YEAR) & (d["year"] <= F.VALIDATION_YEAR)]
    kind = d["flat_type"].astype(str)
    design = d.groupby([kind, d["flat_model"].astype(str)]).size()
    size = d["floor_area_sqm"].astype(float).groupby(kind).quantile([0.05, 0.5, 0.95])
    lease = d["lease_commence_year"].astype(float).groupby(kind).median()
    rows = [("design", t, m, float(n)) for (t, m), n in design.items()]
    rows += [("size", t, {0.05: "p5", 0.5: "median", 0.95: "p95"}[q], float(v))
             for (t, q), v in size.items()]
    rows += [("lease", t, "median", float(v)) for t, v in lease.items()]
    rows += [("storey", "", s, 0.0) for s in sorted(d["storey_range"].astype(str).unique())]
    return pd.DataFrame(rows, columns=["kind", "flat_type", "name", "value"])


def build_all(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every summary, checked against the sales table it was built from."""
    out = {AFFORDABILITY: build_affordability(df), LEASE: build_lease(df),
           MILLION: build_million(df), MONTHLY: build_monthly(df),
           YEARLY: build_yearly(df), RECENT: build_recent(df), FORM: build_form(df)}
    check(out, df)
    return out


def check(summaries: dict[str, pd.DataFrame], df: pd.DataFrame) -> None:
    """Raise ValidationError unless the totals match the sales table and no partial month is
    included. Called on every build, so a bad summary stops the update."""
    d = eda.complete_months(df)
    modern = d[d["year"] >= eda.MODEL_ERA_START]
    aff, lease = summaries[AFFORDABILITY], summaries[LEASE]
    million, monthly, form = summaries[MILLION], summaries[MONTHLY], summaries[FORM]
    n_modern = len(modern)
    n_lease = int(modern["remaining_lease_years"].notna().sum())
    is_all, lease_all = monthly["flat_type"] == ALL, lease["flat_type"] == ALL
    expected = {
        "affordability sales": (aff["sales"].sum(), len(recent_window(df))),
        "lease sales": (lease.loc[lease_all, "sales"].sum(), n_lease),
        "lease sales by flat type": (lease.loc[~lease_all, "sales"].sum(), n_lease),
        "million-dollar sales": (million["million_sales"].sum(),
                                 (d["resale_price"] >= MILLION_PRICE).sum()),
        "monthly sales": (monthly.loc[is_all, "sales"].sum(), n_modern),
        "monthly sales by flat type": (monthly.loc[~is_all, "sales"].sum(), n_modern),
        "yearly sales": (summaries[YEARLY]["transactions"].sum(), len(d)),
        "recent sales": (len(summaries[RECENT]), len(recent_window(df))),
        "sales behind the estimate form": (
            form.loc[form["kind"] == "design", "value"].sum(),
            (modern["year"] <= F.VALIDATION_YEAR).sum()),
    }
    problems = [f"{name}: {int(got):,} but the sales table has {int(want):,}"
                for name, (got, want) in expected.items() if int(got) != int(want)]
    partial = set(df.loc[df["is_partial_month"], "month"])
    for name in (MILLION, MONTHLY, RECENT):
        if partial & set(summaries[name]["month"]):
            problems.append(f"{name}: includes a partial month")
    if problems:
        raise ValidationError("Summary files do not match the sales data: " + "; ".join(problems))


def write(summaries: dict[str, pd.DataFrame], processed_dir: Path) -> None:
    for name, table in summaries.items():
        path = processed_dir / FILES[name]
        tmp = path.with_name(path.name + ".part")
        table.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        log.info("%s: %d rows, %.1f KB", path.name, len(table), path.stat().st_size / 1024)


def load(name: str, processed_dir: Path | None = None) -> pd.DataFrame:
    path = (processed_dir or config.PROCESSED_DIR) / FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m hdb.summaries` first.")
    return pd.read_parquet(path)


# ---------------------------------------------------------------- reading (used by the pages)

def within_budget(affordability: pd.DataFrame, budget: int) -> pd.DataFrame:
    """Per town and flat type: recent sales, and how many were at or below the budget."""
    if budget % BAND_SIZE:
        raise ValueError(f"budget must be a multiple of {BAND_SIZE:,}")
    keys = ["town", "flat_type"]
    inside = affordability["sales"].where(affordability["price_band"] <= budget, 0)
    out = (affordability.assign(sales_within=inside)
           .groupby(keys).agg(sales=("sales", "sum"), sales_within=("sales_within", "sum"),
                              median_price=("median_price", "first")).reset_index())
    out["share_pct"] = out["sales_within"] / out["sales"] * 100
    out["low_sample"] = out["sales"] < eda.MIN_GROUP_SIZE
    return out.sort_values(["share_pct", "median_price"], ascending=[False, True],
                           ignore_index=True)


def million_by_year(million: pd.DataFrame) -> pd.DataFrame:
    year = million["month"].dt.year.rename("year")
    out = million.groupby(year).agg(
        million_sales=("million_sales", "sum"), total_sales=("total_sales", "sum"),
        months=("month", "nunique")).reset_index()
    out["share_pct"] = out["million_sales"] / out["total_sales"] * 100
    out["is_complete"] = out["months"] == 12
    return out


def million_by_town(million: pd.DataFrame, year: int) -> pd.DataFrame:
    d = million[million["month"].dt.year == year]
    out = d.groupby("town")[["million_sales", "total_sales"]].sum().reset_index()
    out["share_pct"] = out["million_sales"] / out["total_sales"] * 100
    return out.sort_values(["million_sales", "town"], ascending=[False, True],
                           ignore_index=True)


SAME_PCT = 0.5  # changes smaller than this are described as "about the same"


def _change(new: float, old: float, more: str, less: str) -> str:
    pct = (new / old - 1) * 100
    if abs(pct) < SAME_PCT:
        return "about the same as"
    return f"{abs(pct):.1f}% {more if pct > 0 else less} than"


def monthly_sentences(monthly: pd.DataFrame) -> list[str]:
    """Plain-English summary of the latest complete month, written by fixed rules (no AI)."""
    total = monthly[monthly["flat_type"] == ALL].set_index("month").sort_index()
    if total.empty:
        return []
    month = total.index[-1]
    now = total.loc[month]
    others = [(m, f"{m:%B %Y}") for m in (month - pd.DateOffset(months=1),
                                          month - pd.DateOffset(years=1)) if m in total.index]

    def compare(col: str, more: str, less: str) -> str:
        parts = [f"{_change(now[col], total.loc[m, col], more, less)} {label}"
                 for m, label in others]
        return f": {' and '.join(parts)}" if parts else ""

    out = [f"**{int(now['sales']):,} flats** were resold in {month:%B %Y}"
           f"{compare('sales', 'more', 'fewer')}.",
           f"The **median price was ${now['median_price']:,.0f}**"
           f"{compare('median_price', 'higher', 'lower')}."]

    year_ago = month - pd.DateOffset(years=1)
    types = monthly[(monthly["flat_type"] != ALL) & (monthly["sales"] >= eda.MIN_GROUP_SIZE)]
    a = types[types["month"] == month].set_index("flat_type")["median_price"]
    b = types[types["month"] == year_ago].set_index("flat_type")["median_price"]
    pct = ((a / b - 1) * 100).dropna().sort_values(ascending=False, kind="stable")
    if len(pct) >= 2:
        def one(flat_type: str) -> str:
            v = pct[flat_type]
            moved = "about the same" if abs(v) < SAME_PCT else \
                f"{'up' if v > 0 else 'down'} {abs(v):.1f}%"
            return f"{flat_type.replace(' ROOM', '-room').lower()} {moved}"
        out.append(f"By flat type, median prices compared with {year_ago:%B %Y}: "
                   + ", ".join(one(t) for t in pct.index) + ".")
        overall = (now["median_price"] / total.loc[year_ago, "median_price"] - 1) * 100
        if abs(overall) >= SAME_PCT and (overall > pct.max() + SAME_PCT
                                         or overall < pct.min() - SAME_PCT):
            side = "rose more" if overall > pct.max() else "fell more"
            out.append(f"The overall median {side} than that of any flat type listed, which "
                       "suggests that different kinds of flats were sold.")
    return out


def main() -> int:
    setup_logging()
    write(build_all(eda.load_resale()), config.PROCESSED_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
