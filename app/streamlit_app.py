"""Singapore HDB Intelligence: public web app (entry point for deployment).

Run locally:
    streamlit run app/streamlit_app.py

Combines the existing pages with a navigation menu. No login, no admin controls, no data
collected from visitors: every page only reads files shipped with the app.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

import notices  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from hdb import config  # noqa: E402

APP_DIR = Path(__file__).resolve().parent


def data_freshness() -> dict:
    """Latest complete month, any partial month, and when the sources were last checked."""
    quality = json.loads((config.REPORTS_DIR / "data_quality.json").read_text("utf-8"))
    cov = quality["coverage"]
    partial = cov.get("partial_months", [])
    complete = cov["last_month"]
    if partial and cov["last_month"] in partial:
        last = pd.Period(cov["last_month"], freq="M") - 1
        complete = str(last)
    checked = quality.get("built_at")
    log_path = config.REPORTS_DIR / "data_updates.json"
    if log_path.exists():
        entries = json.loads(log_path.read_text("utf-8")).get("entries", [])
        ok = [e for e in entries if e.get("status") in ("updated", "no_change")]
        if ok:
            checked = ok[-1]["finished_at"]
    return {"checked": checked, "last_complete_month": complete, "partial_months": partial}


def home() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; max-width: 1180px;}
        .hero {background: linear-gradient(135deg, #0f766e 0%, #134e4a 100%); color: white;
               border-radius: 16px; padding: 30px 32px; margin-bottom: 18px;}
        .hero h1 {color: white !important; font-size: 2.1rem !important; margin: 0 0 6px 0;}
        .hero p {font-size: 1.02rem; opacity: 0.95; margin: 0;}
        .card {background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
               padding: 16px 18px; height: 100%;}
        .card h4 {margin: 0 0 6px 0; font-size: 1.02rem;}
        .card p {color: #475569; font-size: 0.9rem; margin: 0;}
        .caution {background: #fffbeb; border-left: 4px solid #b45309; padding: 10px 14px;
                  border-radius: 6px; font-size: 0.9rem; line-height: 1.5;}
        </style>
        """, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>Singapore HDB Intelligence</h1>'
        "<p>Explore Singapore's HDB resale market and estimate resale prices with an explainable "
        "machine-learning model, built on official open data.</p></div>",
        unsafe_allow_html=True)
    cards = [
        ("🏠 Price estimator", "Enter a flat's details for an estimated price, a likely range "
                               "and the main reasons behind it."),
        ("📊 Market dashboard", "Price trends since 1990, towns, flat types and what drives "
                                "prices, with data-quality notes."),
        ("📈 Model evaluation", "How accurate the models are, where they struggle, and how "
                                "they were tested on unseen years."),
        ("🔍 Model explanations", "Which details the model relies on most, and how each one "
                                  "moves an estimate (SHAP)."),
    ]
    cols = st.columns(4)
    for col, (title, text) in zip(cols, cards, strict=True):
        col.markdown(f'<div class="card"><h4>{title}</h4><p>{text}</p></div>',
                     unsafe_allow_html=True)
    st.write("")
    fresh = data_freshness()
    partial = (f" ({', '.join(fresh['partial_months'])} is still being registered and is "
               "left out of trends)") if fresh["partial_months"] else ""
    st.markdown(f"**Data:** HDB resale transactions up to **{fresh['last_complete_month']}**"
                f"{partial}. Sources last checked {str(fresh['checked'])[:10]}. Source: "
                "data.gov.sg, Singapore Open Data Licence v1.0.")
    st.markdown(
        '<div class="caution">Estimates are statistical summaries of past sales, <b>not</b> '
        "HDB valuations or guaranteed prices. The model knows town-level location only, and is "
        "less reliable for very new flats (lease start after 2021), rare flat types and fast "
        "market changes. This app does not ask for or store personal data and has no login. The "
        "hosting and map providers may receive technical details such as your IP address.</div>",
        unsafe_allow_html=True)


def build_navigation():
    pages = [
        st.Page(home, title="Home", icon="🏢", default=True, url_path="home"),
        st.Page(str(APP_DIR / "estimator_app.py"), title="Price estimator", icon="🏠",
                url_path="estimator"),
        st.Page(str(APP_DIR / "eda_app.py"), title="Market dashboard", icon="📊",
                url_path="market"),
        st.Page(str(APP_DIR / "ml_app.py"), title="Model evaluation", icon="📈",
                url_path="models"),
        st.Page(str(APP_DIR / "xai_app.py"), title="Model explanations", icon="🔍",
                url_path="explanations"),
        st.Page(str(APP_DIR / "echarts_app.py"), title="Interactive Explorer", icon="✨",
                url_path="explorer"),
    ]
    return st.navigation(pages)


if True:  # Streamlit executes this file as a script on every rerun
    page = build_navigation()
    notices.render()  # before the page runs, so st.stop() in a page cannot hide them
    page.run()
