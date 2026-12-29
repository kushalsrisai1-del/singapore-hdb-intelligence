"""Notices shown on every page: non-affiliation, data attribution and the cookie notice.

`streamlit_app.py` calls `render()` once, before the selected page runs, so `st.stop()` or an
error inside a page cannot hide them. `estimator_app.py` calls `render_if_standalone()`, which
only draws them when that file is run on its own (the lighter fallback deployment).
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st
import theme

REPORTS = Path(__file__).resolve().parents[1] / "reports"
MANIFEST = REPORTS / "data_manifest.json"
LICENCE_URL = "https://data.gov.sg/open-data-licence"
NON_AFFILIATION = (
    "Independent student project. Not affiliated with or endorsed by HDB or any government "
    "agency. Estimates are not official valuations.")
# No Accept/Decline: the app's own code sets no cookies, and it cannot block the hosting
# provider's. A "Decline" button would promise something untrue.
# The Privacy page has the details.
COOKIE_NOTICE = "Streamlit, which hosts this site, uses cookies. We add none."
_FULL_APP = theme.IN_FULL_APP
_COOKIES_OK = "_cookie_notice_closed"
_ADDRESS = "_page_address"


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
    with st.container(key="cookie_notice", horizontal=True, vertical_alignment="center"):
        # One slim line under the page. The page area ends above it, so it covers nothing. The
        # right side stays empty for the small Streamlit badge that the hosting shows there.
        st.html("""<style>
            .stApp {--cookie-line: 44px;}
            .stMain:has(.st-key-cookie_notice) {height: calc(100% - var(--cookie-line));
                min-height: 0; flex: none;}
            /* measured from the area beside the sidebar, so the sidebar never hides the line */
            :has(> .stMain .st-key-cookie_notice) {transform: translateZ(0);}
            .st-key-cookie_notice {position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000;
                width: 100%; height: var(--cookie-line); padding: 0 120px 0 24px; gap: 12px;
                flex-wrap: nowrap; background: var(--surface);
                border-top: 1px solid var(--line);}
            .st-key-cookie_notice > :has(style) {display: none;}
            .st-key-cookie_notice > * {flex: none; width: auto;}
            .st-key-cookie_notice [data-testid="stMarkdownContainer"] {margin: 0;}
            .st-key-cookie_notice p {font-size: 14px; line-height: 1.35; color: var(--text2);
                margin: 0;}
            .st-key-cookie_notice button {min-height: 28px; height: 28px; padding: 0 12px;}
            .st-key-cookie_notice button p {color: var(--on_accent);}
            .st-key-cookie_notice a {padding: 0;}
            .st-key-cookie_notice a p {color: var(--text); text-decoration: underline;}
            @media (max-width: 640px) {
                .stApp {--cookie-line: 52px;}
                .st-key-cookie_notice {padding: 0 88px 0 16px;}
                .st-key-cookie_notice p {font-size: 12px;}
                .st-key-cookie_notice > :has(.stMarkdown) {flex: 0 1 auto; min-width: 0;}}
            </style>""")
        st.button("OK", key="cookie_ok", type="primary", on_click=_close_cookie_notice)
        st.markdown(COOKIE_NOTICE)
        if privacy_page is not None:
            st.page_link(privacy_page, label="Privacy")


def _draw(information: dict | None = None) -> None:
    information = information or {}
    _cookie_notice(information.get("privacy"))
    with st.container(key="notices", horizontal=True):
        # Drawn first, displayed last: `order` moves the block below the page content.
        # If the selector ever stops matching, the notices simply appear at the top.
        st.html("<style>.st-key-notices, :has(> .st-key-notices) {order: 999;}"
                ".st-key-notices > :has(style) {display: none;}</style>")
        source = re.sub(r"\[(.+?)\]\((.+?)\) \(.+?\)", r'<a href="\2">\1</a> (\2)',
                        attribution(access_date()))
        st.html(f'<footer class="foot"><p>{NON_AFFILIATION}</p><p>{source}</p></footer>')
        for page in information.values():
            st.page_link(page)


def render(information: dict, page: str = "") -> None:
    """For the full app: draw the notices and tell pages they are already shown.

    The footer keeps its place but is only shown once the page above it is drawn. Otherwise it
    would appear at the top first and jump down. It always shows after 6 seconds.
    `page`: the page's address, so the end of the previous page does not count.
    """
    st.session_state[_FULL_APP] = True
    st.session_state[_ADDRESS] = page
    # Drawn means: this page's end has arrived and its title is there. After a click in the menu
    # the browser removes the old page, with its title, before the server has answered.
    drawn = f":has(.stMain h1):has(.drawn-{page or 'home'})"
    st.html("<style>@keyframes show-footer {to {visibility: visible;}}"
            f".stApp:not({drawn}) :is(.st-key-notices, :has(> .st-key-notices)) "
            "{visibility: hidden; animation: show-footer 1ms 6s forwards;}</style>")
    _draw(information)


def stop_page() -> None:
    """Use this instead of st.stop(), after which nothing more can be drawn."""
    page_is_drawn()
    st.stop()


def page_is_drawn() -> None:
    """Called when the page has been drawn: the footer may show."""
    with st.container(key="page_drawn"):
        st.html("<style>[data-testid=\"stLayoutWrapper\"]:has(> .st-key-page_drawn) "
                "{position: absolute;}</style>")
        st.html(f'<i class="page-drawn drawn-{st.session_state.get(_ADDRESS) or "home"}"></i>')


def render_if_standalone() -> None:
    """For a page run as its own app: draw the notices unless the full app already did."""
    if not st.session_state.get(_FULL_APP):
        _draw()
