"""Shared test fixtures: tiny raw datasets that mimic the real data.gov.sg files."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from hdb.config import get_dataset

HEADER = ["month", "town", "flat_type", "block", "street_name", "storey_range",
          "floor_area_sqm", "flat_model", "lease_commence_date", "resale_price"]


@pytest.fixture(autouse=True)
def no_browser_to_wait_for(monkeypatch):
    """The app waits for the browser's styling on a first view; in tests no browser answers."""
    if "theme" in sys.modules:
        monkeypatch.setattr(sys.modules["theme"], "STYLING_WAIT", 0.0)


def make_raw(rows: list[list[str]], with_lease: bool = False) -> pd.DataFrame:
    cols = HEADER[:-1] + (["remaining_lease"] if with_lease else []) + ["resale_price"]
    return pd.DataFrame(rows, columns=cols, dtype=str)


@pytest.fixture
def raw_1990s() -> pd.DataFrame:
    return make_raw([
        ["1990-01", "ANG MO KIO", "1 ROOM", "309", "ANG MO KIO AVE 1", "10 TO 12", "31",
         "IMPROVED", "1977", "9000"],
        ["1995-06", "BEDOK", "MULTI GENERATION", "1", "BEDOK NTH", "04 TO 06", "150",
         "MULTI GENERATION", "1987", "300000"],
    ])


@pytest.fixture
def raw_2012() -> pd.DataFrame:
    return make_raw([
        ["2012-03", "ANG MO KIO", "2 ROOM", "172", "ANG MO KIO AVE 4", "06 TO 10", "45",
         "Improved", "1986", "250000"],
    ])


@pytest.fixture
def raw_2017() -> pd.DataFrame:
    return make_raw([
        ["2017-01", "ANG MO KIO", "2 ROOM", "406", "ANG MO KIO AVE 10", "10 TO 12", "44",
         "Improved", "1979", "61 years 04 months", "232000"],
        ["2026-12", "PUNGGOL", "4 ROOM", "123A", "PUNGGOL DR", "13 TO 15", "93",
         "Model A", "2018", "90 years 01 month", "650000.50"],
    ], with_lease=True)


@pytest.fixture
def ds_1990s():
    return get_dataset("resale_1990_1999")


@pytest.fixture
def ds_2017():
    return get_dataset("resale_2017_onwards")


TAB_KEYS = ("closer_tab", "accuracy_tab", "reason_tab")


def html(at) -> str:
    """All text the app draws as HTML."""
    return " ".join(h.proto.body for h in at.get("html"))


def every_part(at):
    """The page once for each of its tabs: only the open tab is worked out."""
    labels = [t.label for t in at.tabs]
    yield at
    key = next((k for k in TAB_KEYS if k in at.session_state), None)
    for label in labels[1:]:
        at.session_state[key] = label
        at.run()
        assert not at.exception, label
        yield at
