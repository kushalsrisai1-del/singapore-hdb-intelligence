"""Notices shown on every page: non-affiliation, data attribution and the cookie notice.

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

REPORTS = Path(__file__).resolve().parents[1] / "reports"
MANIFEST = REPORTS / "data_manifest.json"
LICENCE_URL = "https://data.gov.sg/open-data-licence"
NON_AFFILIATION = (
    "Independent student project. Not affiliated with or endorsed by HDB or any government "
    "agency. Estimates are not official valuations.")
# No Accept/Decline: the app's own code sets no cookies, and it cannot block the hosting
# provider's. A "Decline" button would promise something untrue.
COOKIE_NOTICE = (
    "**Cookies:** this app's own code sets no cookies. Its hosting provider, Streamlit, sets "
    "session and analytics cookies, which this app cannot switch off. You can block them in "
    "your browser settings.")
_FULL_APP = "_notices_shown_by_full_app"
_COOKIES_OK = "_cookie_notice_closed"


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


def _close_cookie_notice() -> None:
    st.session_state[_COOKIES_OK] = True


@st.fragment  # pressing OK redraws only this notice, not the whole page
def _cookie_notice(privacy_page) -> None:
    """Shown until OK is pressed; the choice lasts for the visit (nothing extra is stored)."""
    if st.session_state.get(_COOKIES_OK):
        return
    with st.container(key="cookie_notice"):
        # Bottom right, narrow enough to stay clear of the 300 px sidebar on tablet widths, and
        # above the small Streamlit badge that the hosting shows in that corner.
        st.html("""<style>
            .st-key-cookie_notice {position: fixed; right: 12px; bottom: 60px;
                width: min(430px, calc(100vw - 24px)); z-index: 1000;
                background: #ffffff; border: 1px solid #0f766e;
                border-radius: 12px; padding: 14px 18px; gap: 0.5rem;
                box-shadow: 0 6px 24px rgba(15, 23, 42, 0.18);}
            </style>""")
        st.markdown(COOKIE_NOTICE)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button("OK", key="cookie_ok", type="primary", on_click=_close_cookie_notice)
            if privacy_page is not None:
                st.page_link(privacy_page, label="Privacy Policy")


def _draw(privacy_page=None) -> None:
    _cookie_notice(privacy_page)
    with st.container(key="notices"):
        # Drawn first, displayed last: `order` moves the block below the page content.
        # If the selector ever stops matching, the notices simply appear at the top.
        st.html("<style>.st-key-notices, :has(> .st-key-notices) {order: 999;}</style>")
        st.divider()
        st.caption(NON_AFFILIATION)
        st.caption(attribution(access_date()))


def render(privacy_page) -> None:
    """For the full app: draw the notices and tell pages they are already shown."""
    st.session_state[_FULL_APP] = True
    _draw(privacy_page)


def render_if_standalone() -> None:
    """For a page run as its own app: draw the notices unless the full app already did."""
    if not st.session_state.get(_FULL_APP):
        _draw()
