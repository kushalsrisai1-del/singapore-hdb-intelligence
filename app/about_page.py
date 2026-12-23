"""About page: what the project is, how it was made and what it cannot do."""

from __future__ import annotations

import json

import notices
import streamlit as st

st.set_page_config(page_title="HDB Intelligence · About", page_icon="ℹ️", layout="centered")

quality = json.loads((notices.REPORTS / "data_quality.json").read_text("utf-8"))
tested = json.loads((notices.REPORTS / "selected_model" / "test_2026_metrics.json")
                    .read_text("utf-8"))["selected_8_inputs"]
model = json.loads((notices.REPORTS / "selected_model" / "metadata.json").read_text("utf-8"))

st.title("About")
st.markdown(f"""
Singapore HDB Intelligence is an independent student portfolio project. It explores Singapore's
public housing (HDB) resale market and estimates resale prices with a machine-learning model
that explains its answers.

### The data
- {quality["rows"]:,} HDB resale transactions from {quality["coverage"]["first_month"][:4]} to
  {quality["coverage"]["last_month"][:4]}, the HDB Resale Price Index and the URA planning area
  boundaries. All come from [data.gov.sg](https://data.gov.sg).
- The latest month is left out of trends while HDB is still registering its sales.
- The app uses a saved copy of the data, not a live feed.

### The model
- **{model["name"].split(" (")[0]}**, trained on {model["training_rows"]:,} sales from
  {model["training_period"][:4]} to {model["training_period"][-7:-3]}.
- Tested once on {tested["rows"]:,} sales from January to November 2026 that it had never seen:
  half of its estimates were within **{tested["median_ape_pct"]:.1f}%** of the actual price, and
  **{tested["within_10pct"]:.0f}%** were within 10%.
- Each estimate comes with the main reasons behind it (exact SHAP values).

### What it cannot do
- It is **not a valuation**. HDB's valuation process is separate.
- It knows the town, not the exact address, condition, renovation or view.
- It is less reliable for very new flats, rare flat types and fast-moving markets.

### Built with
Open-source software, including Python, pandas, scikit-learn, Streamlit, Plotly and Apache
ECharts. The map background is from [CARTO](https://carto.com/attributions) and
[OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
""")
