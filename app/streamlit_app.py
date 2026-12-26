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
import shared_data  # noqa: E402
import streamlit as st  # noqa: E402

from hdb import config, summaries  # noqa: E402

APP_DIR = Path(__file__).resolve().parent


def data_freshness() -> dict:
    """Latest complete month, any partial month, and the most honest date label available:
    the last source check from the update log, or else the date the data was built."""
    quality = json.loads((config.REPORTS_DIR / "data_quality.json").read_text("utf-8"))
    cov = quality["coverage"]
    partial = cov.get("partial_months", [])
    complete = cov["last_month"]
    if partial and cov["last_month"] in partial:
        last = pd.Period(cov["last_month"], freq="M") - 1
        complete = str(last)
    label, when = "Data built on", quality.get("built_at")
    log_path = config.REPORTS_DIR / "data_updates.json"
    if log_path.exists():
        entries = json.loads(log_path.read_text("utf-8")).get("entries", [])
        ok = [e for e in entries if e.get("status") in ("updated", "no_change")]
        if ok:
            label, when = "Sources last checked", ok[-1]["finished_at"]
    return {"date_label": label, "date": str(when)[:10],
            "last_complete_month": complete, "partial_months": partial}


def monthly_summary() -> None:
    """Latest month in plain sentences, written by fixed rules from a small summary file."""
    sentences = summaries.monthly_sentences(shared_data.summary(summaries.MONTHLY))
    if not sentences:
        return
    with st.container(border=True, key="monthly_summary"):
        st.markdown(f"#### Latest month: {shared_data.latest_summary_month():%B %Y}")
        st.markdown("\n".join(f"- {s}" for s in sentences).replace("$", "\\$"))
        st.caption("Written by fixed rules from official sales, no AI. A median can move because "
                   "different flats were sold, not only because prices changed. Prices are not "
                   "adjusted for inflation.")


def home() -> None:
    st.set_page_config(page_title="Singapore HDB Intelligence", page_icon="🏢", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; max-width: 1180px;}
        .hero {background: linear-gradient(135deg, #0f766e 0%, #134e4a 100%); color: white;
               border-radius: 16px; padding: 30px 32px; margin-bottom: 18px;}
        .hero h1 {color: white !important; font-size: 2.1rem !important; margin: 0 0 6px 0;}
        .hero p {font-size: 1.02rem; opacity: 0.95; margin: 0;}
        /* Cards: the link's ::after covers the whole card, so all of it is clickable. */
        [class*="st-key-card_"] {position: relative; background: #fff; gap: 0.3rem;
               border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px 18px;
               min-height: 128px;}
        [class*="st-key-card_"]:hover, [class*="st-key-card_"]:focus-within {
               border-color: #0f766e; box-shadow: 0 2px 10px rgba(15, 118, 110, 0.15);}
        [class*="st-key-card_"] * {position: static !important;}
        [class*="st-key-card_"] a {padding-left: 0; background: transparent !important;}
        [class*="st-key-card_"] a::after {content: ""; position: absolute; inset: 0;
               border-radius: 12px;}
        [class*="st-key-card_"] a * {white-space: normal !important; overflow: visible;}
        /* On narrower screens the cards wrap onto more rows instead of squeezing. */
        [data-testid="stHorizontalBlock"]:has([class*="st-key-card_"]) {flex-wrap: wrap;}
        [data-testid="stHorizontalBlock"]:has([class*="st-key-card_"]) >
               [data-testid="stColumn"] {min-width: 230px; flex: 1 1 230px;}
        [class*="st-key-card_"] [data-testid="stMarkdown"] p {color: #475569;
               font-size: 0.9rem; margin: 0;}
        [class*="st-key-card_"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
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
        ("estimator", "Enter a flat's details for an estimated price, a likely range and the main "
                      "reasons behind it."),
        ("affordability", "Enter a budget and see which towns and flat types fit, based on recent "
                          "sales."),
        ("market", "Price trends since 1990, towns, flat types and what drives prices, with "
                   "data-quality notes."),
        ("lease", "How prices differ as the remaining lease gets shorter, compared fairly."),
        ("million", "How many flats sold for $1,000,000 or more, over time and on a map by "
                    "town."),
        ("explorer", "Zoom into price trends, compare towns and flat types on a heatmap, and see "
                     "towns ranked."),
        ("models", "How accurate the models are, where they struggle, and how they were tested "
                   "on unseen years."),
        ("explanations", "Which details the model relies on most, and how each one moves an "
                         "estimate (SHAP)."),
    ]
    # One row of columns: the CSS above wraps it to as many cards per line as fit.
    for col, (key, text) in zip(st.columns(len(cards)), cards, strict=True):
        with col.container(key=f"card_{key}"):
            st.page_link(PAGES[key], label=f"**{PAGES[key].title}**")
            st.markdown(text.replace("$", "\\$"))  # "$" would start a formula
    st.write("")
    monthly_summary()
    fresh = data_freshness()
    partial = (f" ({', '.join(fresh['partial_months'])} is still being registered and is "
               "left out of trends)") if fresh["partial_months"] else ""
    st.markdown(f"**Data:** HDB resale transactions up to **{fresh['last_complete_month']}**"
                f"{partial}. {fresh['date_label']} {fresh['date']}. Source: "
                "data.gov.sg, Singapore Open Data Licence v1.0.")
    st.markdown(
        '<div class="caution">Estimates are statistical summaries of past sales, <b>not</b> '
        "HDB valuations or guaranteed prices. The model knows town-level location only, and is "
        "less reliable for very new flats (lease start after 2021), rare flat types and fast "
        "market changes. This app does not ask for or store personal data and has no login. The "
        "hosting and map providers may receive technical details such as your IP address.</div>",
        unsafe_allow_html=True)


def _page(filename: str, title: str, icon: str, url_path: str):
    return st.Page(str(APP_DIR / filename), title=title, icon=icon, url_path=url_path)


# Also used by the Home cards and the cookie notice to link to a page.
PAGES = {
    "home": st.Page(home, title="Home", icon="🏢", default=True, url_path="home"),
    "estimator": _page("estimator_app.py", "Price estimator", "🏠", "estimator"),
    "affordability": _page("affordability_app.py", "Affordability", "💰", "affordability"),
    "market": _page("eda_app.py", "Market dashboard", "📊", "market"),
    "lease": _page("lease_app.py", "Lease decay", "⏳", "lease"),
    "million": _page("million_app.py", "Million-dollar flats", "💎", "million"),
    "explorer": _page("echarts_app.py", "Interactive Explorer", "✨", "explorer"),
    "models": _page("ml_app.py", "Model evaluation", "📈", "models"),
    "explanations": _page("xai_app.py", "Model explanations", "🔍", "explanations"),
}
INFORMATION = {
    "about": _page("about_page.py", "About", "ℹ️", "about"),
    "privacy": _page("privacy_page.py", "Privacy Policy", "🔒", "privacy"),
    "terms": _page("terms_page.py", "Terms and Conditions", "📄", "terms"),
}


def build_navigation():
    return st.navigation({"": list(PAGES.values()), "Information": list(INFORMATION.values())})


if True:  # Streamlit executes this file as a script on every rerun
    page = build_navigation()
    # Before the page runs, so st.stop() in a page cannot hide them
    notices.render(INFORMATION["privacy"])
    page.run()
