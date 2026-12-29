# Compare towns page (Apache ECharts)

**Page:** "Compare towns" in the app menu under Buying, URL path `/explorer`. It was called
"Interactive Explorer" before the redesign of 29 Dec 2026.
**Code:** `app/echarts_app.py` (page) and `src/hdb/explorer.py` (chart data, plain functions,
tested in `tests/test_explorer.py`).

## What ECharts is

[Apache ECharts](https://echarts.apache.org/) is a free, open-source JavaScript charting
library (Apache License 2.0). Charts are drawn in the visitor's browser, which makes zooming,
hovering and highlighting fast. It is embedded in Streamlit with the open-source
[streamlit-echarts](https://github.com/andfanilo/streamlit-echarts) component (MIT licence),
pinned to version 0.7.0 (requires Streamlit 1.53 or newer; tested with 1.68.0).

The page adds no new data or pipeline. It uses small cached answers worked out from the shared
sales table (`town_ranking`, `town_heatmap` and `monthly_prices` in `app/shared_data.py`). As on
Price trends, the **partial month is left out**. The default year is the **latest complete
year**; incomplete years are labelled "(not complete yet)".

## The three charts

| Chart | What it shows | Interaction |
|---|---|---|
| **Prices month by month** | Monthly median resale price, 1990 to the latest complete month. One line for all flats, or one line per selected flat type (same colours as Price trends). A gap means no sales of that type in that month. | Zoom slider under the chart (slider only, so the mouse wheel keeps scrolling the page); flat-type filter; hover for exact values |
| **Prices by town and flat type** | Heatmap of the median price per square metre for every town and flat type in one year. Darker means more expensive in the light look, and brighter in the dark look. Towns are sorted from most to least expensive. The colour scale covers the middle 90% of cells, so a few extreme cells (e.g. Central Area) do not wash out the rest; they share the last colour. | Year selector; hover shows price per sqm and the number of sales (cells with fewer than 30 sales are marked less reliable); drag the colour scale to highlight a price range |
| **Which towns cost the most?** | Towns ranked by median price per sqm in one year, either across all flats or within one flat type (fairer, because towns sell different mixes of flats). The page starts with 4 Room flats. Faded bars have fewer than 30 sales. | Year and flat-type selectors; hover shows the number of sales |

Limitations are the same as on Price trends: prices are nominal, location is town level
only, and the month definition changes in March 2012 (approval date to registration date).

## Possible next steps (not in this version)

- An actual-vs-predicted chart for the selected model's 2026 test results.
