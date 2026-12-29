"""Data shared by all app pages, loaded once per server and never copied.

`st.cache_resource` keeps ONE read-only object in memory for every visitor and page.
(`st.cache_data` would hand each caller its own copy, multiplying memory use.)
Callers must not modify these DataFrames in place.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pandas as pd
import streamlit as st

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:  # lets a page run on hosting that does not install the package
    sys.path.insert(0, str(_SRC))

from hdb import config, eda, explorer, summaries, town_map  # noqa: E402
from hdb import estimator as ES  # noqa: E402
from hdb import features as F  # noqa: E402

# Work on the full sales table is done by one visitor at a time. The answers are small and
# cached, so others with the same choices get them at once. Without this, several visitors
# opening Price trends together each needed their own temporary copies of the table.
_ONE_AT_A_TIME = threading.RLock()
Choice = tuple[tuple[int, int], tuple[str, ...], tuple[str, ...]]  # years, towns, flat types

# The only columns the Market dashboard and Interactive Explorer use. Leaving out the other 11
# (street name, block, ...) saves memory. A page that needs another column must add it here.
DASHBOARD_COLUMNS = [
    "month", "year", "town", "flat_type", "resale_price", "price_per_sqm", "floor_area_sqm",
    "storey_range", "storey_mid", "remaining_lease_years", "lease_commence_year", "date_basis",
    "is_partial_month",
]


@st.cache_resource(show_spinner="Loading resale data…")
def resale_complete_months() -> pd.DataFrame:
    """All sales except the partial month (used by every trend and chart).

    Only this version is kept in memory: the table that still includes the partial month is
    released as soon as this one has been made.
    """
    return eda.complete_months(eda.load_resale(columns=DASHBOARD_COLUMNS))


@st.cache_resource(show_spinner=False, max_entries=3, ttl=900)  # bounded worst case
def resale_filtered(years: tuple[int, int], towns: tuple[str, ...],
                    flat_types: tuple[str, ...]) -> pd.DataFrame:
    """Filtered view shared by all visitors using the same filters (no per-visit copy).
    Without filters it returns the shared table itself."""
    df = resale_complete_months()
    lo, hi = int(df["year"].min()), int(df["year"].max())
    if years[0] <= lo and years[1] >= hi and not towns and not flat_types:
        return df
    return eda.filter_data(df, years, list(towns) or None, list(flat_types) or None)


def _small_answer(entries: int = 24):
    """Cache a small result worked out from the full table, for an hour at most."""
    def wrap(fn):
        def locked(*args):
            with _ONE_AT_A_TIME:
                return fn(*args)
        locked.__qualname__, locked.__doc__ = fn.__qualname__, fn.__doc__
        locked.__module__ = fn.__module__
        return st.cache_data(show_spinner=False, max_entries=entries, ttl=3600)(locked)
    return wrap


@_small_answer(4)
def table_facts() -> dict:
    """Years, towns and flat types that can be chosen, and the last complete month."""
    df = resale_complete_months()
    years, default, complete = explorer.year_options(df)
    return {"years": years, "default_year": default, "complete_years": complete,
            "towns": sorted(map(str, df["town"].unique())),
            "flat_types": explorer.flat_types_in(df), "last_month": df["month"].max(),
            "rows": len(df)}


@_small_answer(48)
def sales_count(choice: Choice) -> int:
    return len(resale_filtered(*choice))


@_small_answer(48)
def trend(choice: Choice, freq: str, by: str | None = None) -> pd.DataFrame:
    """Median price and sales per year, quarter or month (see eda.price_trend).

    A period is complete when all its months have passed and are in the data, also for a town
    or flat type that had no sale in some of those months.
    """
    out = eda.price_trend(resale_filtered(*choice), freq, by)
    months = {"Y": 12, "Q": 3, "M": 1}[freq]
    end = out["period_start"] + pd.DateOffset(months=months - 1)
    out["is_complete"] = end <= resale_complete_months()["month"].max()
    return out


@_small_answer()
def year_groups(choice: Choice, year: int, by: str) -> pd.DataFrame:
    """Median prices and sales of one year per town or flat type."""
    snap = eda.filter_data(resale_filtered(*choice), years=(year, year))
    return eda.group_summary(snap, by).assign(**{by: lambda d: d[by].astype(str)})


@_small_answer()
def year_prices(choice: Choice, year: int) -> dict:
    """Prices of one year per flat type, and the median price per square metre of them all."""
    snap = eda.filter_data(resale_filtered(*choice), years=(year, year))
    return {"median_psm": float(snap["price_per_sqm"].median()),
            "prices": {str(t): g.to_numpy(float) for t, g in
                       snap.groupby("flat_type", observed=True)["resale_price"]}}


@_small_answer()
def growth(choice: Choice, start: int, end: int) -> pd.DataFrame:
    return eda.town_growth(resale_filtered(*choice), start, end)


@_small_answer()
def flat_type_mix(choice: Choice) -> pd.DataFrame:
    return eda.flat_type_mix(resale_filtered(*choice)).rename(columns=str)


@_small_answer()
def against_index(start_year: int) -> pd.DataFrame:
    return eda.quarterly_vs_index(resale_complete_months(), price_index(), start_year=start_year)


@_small_answer(8)
def price_drivers(choice: Choice, details: tuple[str, ...]) -> dict | None:
    """Floor level, years left and links between details, for sales from 2017 onwards."""
    data = resale_filtered(*choice)
    modern = eda.filter_data(data, years=(max(eda.MODEL_ERA_START, choice[0][0]), choice[0][1]))
    if modern.empty:
        return None
    text = {"storey_range": str, "lease_band": str}
    lease = eda.premium_by(eda.add_lease_band(modern), "lease_band")
    return {"floors": eda.premium_by(modern, "storey_range").astype({"storey_range": str}),
            "lease": lease.astype({"lease_band": text["lease_band"]}),
            "links": eda.correlations(modern, list(details)),
            "years": sorted(int(y) for y in modern["year"].unique()),
            "complete_years": eda.complete_years(modern)}


@_small_answer(4)
def size_sample(choice: Choice, year: int) -> pd.DataFrame:
    """Up to 12,000 sales of one year, picked at random, for the size chart."""
    d = eda.filter_data(resale_filtered(*choice), years=(year, year))
    d = d.sample(min(len(d), 12_000), random_state=7)
    return d[["floor_area_sqm", "resale_price", "flat_type", "town", "storey_range"]]


@_small_answer(2)
def record_date_change() -> pd.DataFrame:
    return eda.date_basis_boundary(resale_complete_months())


@_small_answer(32)
def town_ranking(year: int, flat_type: str) -> dict:
    return explorer.ranking_data(resale_complete_months(), year, flat_type)


@_small_answer(24)
def town_heatmap(year: int) -> dict:
    return explorer.heatmap_data(resale_complete_months(), year)


@_small_answer(16)
def monthly_prices(flat_types: tuple[str, ...]) -> dict:
    return explorer.trend_data(resale_complete_months(), list(flat_types) or None)


def yearly_trend(town: str, flat_type: str) -> pd.DataFrame:
    """The yearly trend of one town and flat type from the small summary file."""
    d = summary(summaries.YEARLY)
    d = d[(d["town"] == town) & (d["flat_type"] == flat_type)].reset_index(drop=True)
    end = latest_summary_month()
    return d.assign(period=d["year"].astype(str),
                    period_start=pd.to_datetime(d["year"].astype(str) + "-01-01"),
                    is_complete=pd.to_datetime(d["year"].astype(str) + "-12-01") <= end)


@st.cache_resource(show_spinner=False)
def summary(name: str) -> pd.DataFrame:
    """One small summary file (see hdb.summaries). Pages that use only these stay light."""
    return summaries.load(name)


def latest_summary_month() -> pd.Timestamp:
    """The latest complete month covered by the summary files."""
    return summary(summaries.MONTHLY)["month"].max()


@st.cache_resource(show_spinner=False)
def planning_areas() -> dict:
    """Map boundaries, shared by the Market dashboard and Million-dollar flats pages."""
    return json.loads((config.PROCESSED_DIR / "planning_areas.geojson").read_text("utf-8"))


@st.cache_resource(show_spinner=False)
def town_areas() -> dict:
    """The simplified map drawn on the front page and on Price trends."""
    return town_map.load_areas(config.PROCESSED_DIR / "planning_areas.geojson")


@st.cache_resource(show_spinner=False)
def estimator_parts() -> tuple:
    """The price model, its description, the form's choices and the range of its misses."""
    from hdb.selection import load_selected  # only when an estimate is needed
    model, meta = load_selected()
    form = ES.form_options_from_summary(summary(summaries.FORM), latest_summary_month(), meta)
    return model, meta, form, ES.error_quantiles()


@st.cache_resource(show_spinner=False)
def price_index() -> pd.DataFrame:
    return eda.load_price_index()


@st.cache_resource(show_spinner="Preparing model data…")
def model_data() -> pd.DataFrame:
    """2017+ complete months with model inputs (same preparation as training).

    Reads only the recent file (2017 onwards), so the estimator alone does not need the
    full 1990-2026 table in memory (lighter estimator-only deployment).
    """
    recent = pd.read_parquet(config.PROCESSED_DIR / config.RESALE_RECENT_FILE)
    return F.prepare_model_data(recent, price_index())


@st.cache_resource(show_spinner=False)
def test_2026() -> pd.DataFrame:
    return F.split(model_data())["test"]
