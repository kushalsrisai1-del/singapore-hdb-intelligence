"""Data shared by all app pages, loaded once per server and never copied.

`st.cache_resource` keeps ONE read-only object in memory for every visitor and page.
(`st.cache_data` would hand each caller its own copy, multiplying memory use.)
Callers must not modify these DataFrames in place.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:  # lets a page run on hosting that does not install the package
    sys.path.insert(0, str(_SRC))

from hdb import config, eda, summaries  # noqa: E402
from hdb import features as F  # noqa: E402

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
