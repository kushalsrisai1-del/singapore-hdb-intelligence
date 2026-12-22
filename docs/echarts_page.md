# Interactive Explorer page (Apache ECharts)

**Page:** "Interactive Explorer" (✨) in the app menu, URL path `/explorer`.
**Code:** `app/echarts_app.py` (page) and `src/hdb/explorer.py` (chart data, plain functions,
tested in `tests/test_explorer.py`).

## What ECharts is

[Apache ECharts](https://echarts.apache.org/) is a free, open-source JavaScript charting
library (Apache License 2.0). Charts are drawn in the visitor's browser, which makes zooming,
hovering and highlighting fast. It is embedded in Streamlit with the open-source
[streamlit-echarts](https://github.com/andfanilo/streamlit-echarts) component (MIT licence),
pinned to version 0.7.0 (requires Streamlit 1.53 or newer; tested with 1.68.0).

The page adds no new data or pipeline. It reuses the shared, cached data
(`shared_data.resale_complete_months()`) and the EDA helpers (`eda.price_trend`,
`eda.group_summary`). As on the Market dashboard, the **partial month is left out** and the
default year is the **latest complete year**; incomplete years are labelled "(incomplete)".

## The three charts

| Chart | What it shows | Interaction |
|---|---|---|
| **Price trend** | Monthly median resale price, 1990 to the latest complete month. One line for all flats, or one line per selected flat type (same colours as the Market dashboard). A gap means no sales of that type in that month. | Zoom slider under the chart (slider only, so the mouse wheel keeps scrolling the page); flat-type filter; hover for exact values |
| **Price per sqm by town and flat type** | Heatmap of the median price per square metre for every town and flat type in one year. Darker = more expensive. Towns are sorted from most to least expensive. The colour scale covers the middle 90% of cells, so a few extreme cells (e.g. Central Area) do not wash out the rest; they show at the darkest shade. | Year selector; hover shows price per sqm and the number of sales (cells with fewer than 30 sales are marked less reliable); drag the colour scale to highlight a price range |
| **Town ranking** | Towns ranked by median price per sqm in one year, either across all flats or within one flat type (fairer, because towns sell different mixes of flats). Light bars have fewer than 30 sales. | Year and flat-type selectors; hover shows the number of sales |

Limitations are the same as the Market dashboard: prices are nominal, location is town level
only, and the month definition changes in March 2012 (approval date to registration date).

## Possible next steps (not in this version)

- A Singapore map of towns or planning areas drawn with ECharts.
- An actual-vs-predicted chart for the selected model's 2026 test results.
