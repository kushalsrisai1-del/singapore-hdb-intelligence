"""Singapore HDB Intelligence: public web app (entry point for deployment).

Run locally:
    streamlit run app/streamlit_app.py

Combines the existing pages with a navigation menu. No login, no admin controls, no data
collected from visitors: every page only reads files shipped with the app.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

import home_page  # noqa: E402
import notices  # noqa: E402
import streamlit as st  # noqa: E402
import theme  # noqa: E402

APP_DIR = Path(__file__).resolve().parent


def home() -> None:
    st.set_page_config(page_title="Singapore HDB Intelligence", page_icon="🏢", layout="wide")
    home_page.render(PAGES)


def _page(filename: str, title: str, url_path: str):
    return st.Page(str(APP_DIR / filename), title=title, url_path=url_path)


# Also used by the links on Home and the cookie notice to link to a page.
PAGES = {
    "home": st.Page(home, title="Home", default=True, url_path="home"),
    "estimator": _page("estimator_app.py", "Estimate a price", "estimator"),
    "affordability": _page("affordability_app.py", "What can I afford?", "affordability"),
    "explorer": _page("echarts_app.py", "Compare towns", "explorer"),
    "market": _page("eda_app.py", "Price trends", "market"),
    "lease": _page("lease_app.py", "Lease left on a flat", "lease"),
    "million": _page("million_app.py", "Million-dollar flats", "million"),
    "models": _page("ml_app.py", "How accurate is it?", "models"),
    "explanations": _page("xai_app.py", "How the price is worked out", "explanations"),
}
INFORMATION = {
    "about": _page("about_page.py", "About", "about"),
    "privacy": _page("privacy_page.py", "Privacy", "privacy"),
    "terms": _page("terms_page.py", "Terms", "terms"),
}
# The menu: Home, then four short lists
MENU = {
    "": ["home"],
    "Buying": ["estimator", "affordability", "explorer"],
    "Market": ["market", "lease", "million"],
    "How it works": ["models", "explanations"],
}


def build_navigation():
    menu = {name: [PAGES[key] for key in keys] for name, keys in MENU.items()}
    return st.navigation(menu | {"Information": list(INFORMATION.values())}, position="top")


if True:  # Streamlit executes this file as a script on every rerun
    page = build_navigation()
    theme.apply()
    if "_styled" not in st.session_state:  # first view: let the styling arrive before the
        st.session_state["_styled"] = True  # content, so nothing moves while the page fills in
        time.sleep(0.25)
    theme.switch([p.url_path for p in (*PAGES.values(), *INFORMATION.values()) if p.url_path])
    # Before the page runs, so st.stop() in a page cannot hide them
    notices.render(INFORMATION)
    page.run()
