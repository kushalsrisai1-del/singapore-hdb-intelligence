"""About page: what the project is, how it was made and what it cannot do."""

from __future__ import annotations

import json

import notices
import page_ui as ui
import pandas as pd
import streamlit as st

from hdb import config

st.set_page_config(page_title="HDB Intelligence · About", page_icon="ℹ️", layout="wide")

quality = json.loads((notices.REPORTS / "data_quality.json").read_text("utf-8"))
tested = json.loads((notices.REPORTS / "selected_model" / "test_2026_metrics.json")
                    .read_text("utf-8"))["selected_8_inputs"]
model = json.loads((notices.REPORTS / "selected_model" / "metadata.json").read_text("utf-8"))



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


def month(m: str) -> str:
    """'2026-11' -> 'November 2026'."""
    return f"{pd.Timestamp(m):%B %Y}"


fresh = data_freshness()
partial = (f" ({', '.join(map(month, fresh['partial_months']))} is still being recorded and is "
           "left out of trends)") if fresh["partial_months"] else ""
ui.header("About", "Find out what this site does and where its data comes from.", "about")
READING = st.container(key="reading")
READING.markdown(f"""
### What it does
Singapore HDB Intelligence is an independent student portfolio project. It shows what HDB resale
flats have sold for, estimates what a flat could sell for, and explains each estimate. HDB is the
Housing & Development Board, which builds Singapore's public housing. A resale flat is one sold by
its owner, not new from HDB.

### Where the data comes from
- {quality["rows"]:,} official sales from {quality["coverage"]["first_month"][:4]} to
  {quality["coverage"]["last_month"][:4]}, HDB's Resale Price Index (it tracks overall resale
  prices) and map areas from the Urban Redevelopment Authority (URA). All of it is from
  [data.gov.sg](https://data.gov.sg).
- The latest month is left out of trends while HDB is still recording its sales.
- The site uses a saved copy of the data, not a live feed. It has resale flats sold up to
  **{month(fresh["last_complete_month"])}**{partial}.
- {fresh["date_label"]} {fresh["date"]}. Source: data.gov.sg, Singapore Open Data Licence v1.0.

### How the estimator works
- It learned from {model["training_rows"]:,} sales between {model["training_period"][:4]} and
  {model["training_period"][-7:-3]}. This is called machine learning: the computer finds patterns
  in past sales.
- We checked it once on {tested["rows"]:,} sales from January to November 2026 that it had never
  seen. Half of its estimates were within **{tested["median_ape_pct"]:.1f}%** of the real price, and
  **{tested["within_10pct"]:.0f}%** were within 10%.
- Each estimate comes with the main reasons behind it.

### What it cannot do
- It is **not a valuation**. HDB's valuation process is separate, and estimates are not
  guaranteed prices.
- It knows the town, not the exact address, condition, renovation or view.
- It is less reliable for very new flats (lease began after 2021), rare flat types and times when
  prices move fast.

### Your privacy
This app does not ask for or store personal data and has no login. The hosting and map providers
may receive technical details such as your IP address.

### Built with
Free, open-source software, including Python, pandas, scikit-learn, Streamlit, Plotly and Apache
ECharts. The map background is from [CARTO](https://carto.com/attributions) and
[OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
""")
