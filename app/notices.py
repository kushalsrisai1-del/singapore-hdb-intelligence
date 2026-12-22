"""Legal notices shown on every page: non-affiliation and data attribution.

`streamlit_app.py` calls `render()` once, before the selected page runs, so `st.stop()` or an
error inside a page cannot hide them. `estimator_app.py` calls `render_if_standalone()`, which
only draws them when that file is run on its own (the lighter fallback deployment).
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

MANIFEST = Path(__file__).resolve().parents[1] / "reports" / "data_manifest.json"
LICENCE_URL = "https://data.gov.sg/open-data-licence"
NON_AFFILIATION = (
    "Independent student project. Not affiliated with or endorsed by HDB or any government "
    "agency. Estimates are not official valuations.")
_FULL_APP = "_notices_shown_by_full_app"


def access_date(manifest: Path | None = None) -> date:
    """Singapore date of the most recent dataset download recorded in the data manifest."""
    records = json.loads((manifest or MANIFEST).read_text("utf-8")).values()
    latest = max(datetime.fromisoformat(r["downloaded_at"]) for r in records)
    return latest.astimezone(ZoneInfo("Asia/Singapore")).date()


def attribution(accessed: date) -> str:
    return (
        "Contains information from the HDB Resale Flat Prices datasets, the HDB Resale Price "
        "Index and the URA Master Plan 2019 Planning Area Boundary, accessed from data.gov.sg "
        f"on {accessed.day} {accessed:%B %Y}, made available under the terms of the "
        f"[Singapore Open Data Licence version 1.0]({LICENCE_URL}) ({LICENCE_URL}).")


def _draw() -> None:
    with st.container(key="notices"):
        # Drawn first, displayed last: `order` moves the block below the page content.
        # If the selector ever stops matching, the notices simply appear at the top.
        st.html("<style>.st-key-notices, :has(> .st-key-notices) {order: 999;}</style>")
        st.divider()
        st.caption(NON_AFFILIATION)
        st.caption(attribution(access_date()))


def render() -> None:
    """For the full app: draw the notices and tell pages they are already shown."""
    st.session_state[_FULL_APP] = True
    _draw()


def render_if_standalone() -> None:
    """For a page run as its own app: draw the notices unless the full app already did."""
    if not st.session_state.get(_FULL_APP):
        _draw()
