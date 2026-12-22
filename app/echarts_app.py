"""Interactive Explorer: the HDB resale data drawn with Apache ECharts.

Page of the public app (registered in streamlit_app.py). It reuses the shared, cached data
and the EDA helpers; the chart data is prepared by plain functions in `hdb.explorer`.
The partial month is left out, as on the Market dashboard.
"""

from __future__ import annotations

import json

import shared_data
import streamlit as st
from streamlit_echarts import JsCode, st_echarts

from hdb import explorer

st.set_page_config(page_title="HDB Intelligence · Interactive Explorer", page_icon="✨",
                   layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1320px;}
    h1 {font-size: 1.9rem !important; font-weight: 700 !important; margin-bottom: 0 !important;}
    h3 {font-size: 1.15rem !important; font-weight: 650 !important; margin-top: 1.4rem !important;
        margin-bottom: 0.2rem !important;}
    .subtitle {color: #475569; font-size: 0.95rem; margin: 0.2rem 0 0.9rem 0;}
    .badge {display: inline-block; background: #ccfbf1; color: #115e59; font-size: 0.72rem;
            font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: 8px;
            vertical-align: middle; letter-spacing: 0.03em;}
    .explain {color: #475569; font-size: 0.86rem; line-height: 1.45; margin: -0.4rem 0 0.6rem 0;}
    .explain b {color: #1f2937;}
    .chips {margin: 0 0 0.6rem 0;}
    .chip {display: inline-block; background: #fff7ed; color: #9a3412; border: 1px solid #fed7aa;
           font-size: 0.78rem; padding: 3px 10px; border-radius: 999px; margin: 0 6px 6px 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

# JavaScript formatters for "$" labels (ECharts runs them in the visitor's browser).
MONEY = JsCode("function (v) { return v == null ? '–' : "
               "'$' + Math.round(v).toLocaleString('en-SG'); }")
MONEY_K = JsCode("function (v) { return '$' + Math.round(v / 1000) + 'k'; }")
BAR_LABEL = JsCode("function (p) { return '$' + p.value.toLocaleString('en-SG'); }")
BAR_TIP = JsCode(
    "function (ps) { var p = ps[0]; return '<b>' + p.name + '</b><br/>$' + "
    "p.value.toLocaleString('en-SG') + ' per sqm<br/>' + p.data.sales + ' sales' + "
    "(p.data.sales < 30 ? ' (few sales: less reliable)' : ''); }")


def heat_tip(towns: list[str], types: list[str]) -> JsCode:
    return JsCode(
        f"function (p) {{ var towns = {json.dumps(towns)}; var types = {json.dumps(types)}; "
        "var v = p.value; return '<b>' + towns[v[1]] + '</b> · ' + types[v[0]] + "
        "'<br/>$' + v[2].toLocaleString('en-SG') + ' per sqm<br/>' + v[3] + ' sales' + "
        "(v[4] ? ' (few sales: less reliable)' : ''); }")


def explain(text: str) -> None:
    st.markdown(f'<div class="explain">{text}</div>', unsafe_allow_html=True)


def chips(items: list[str]) -> None:
    st.markdown('<div class="chips">' + "".join(f'<span class="chip">⚠ {i}</span>'
                                                for i in items) + "</div>",
                unsafe_allow_html=True)


# ---------------------------------------------------------------- data (cached)

df = shared_data.resale_complete_months()  # shared, read-only; partial month removed


@st.cache_data(show_spinner=False, max_entries=32)
def trend_cached(flat_types: tuple[str, ...]) -> dict:
    return explorer.trend_data(df, list(flat_types) or None)


@st.cache_data(show_spinner=False, max_entries=40)
def heatmap_cached(year: int) -> dict:
    return explorer.heatmap_data(df, year)


@st.cache_data(show_spinner=False, max_entries=80)
def ranking_cached(year: int, flat_type: str) -> dict:
    return explorer.ranking_data(df, year, flat_type)


years, default_year, complete = explorer.year_options(df)
types = explorer.flat_types_in(df)


def year_label(y: int) -> str:
    return f"{y}" if y in complete else f"{y} (incomplete)"


# ---------------------------------------------------------------- page

st.markdown('<h1>Interactive Explorer <span class="badge">APACHE ECHARTS</span></h1>',
            unsafe_allow_html=True)
st.markdown('<p class="subtitle">The same official resale data as the Market dashboard, drawn '
            'with Apache ECharts: zoom, hover and compare. Hover over any point or cell for '
            'exact values.</p>', unsafe_allow_html=True)
chips(["Mar 2012: month definition changes (approval → registration date)"]
      + ([f"{years[-1]} incomplete: partial month excluded"] if years[-1] not in complete
         else [])
      + ["Prices are nominal (not inflation-adjusted)"])

# a. price trend
st.markdown("### Price trend")
picked = st.multiselect("Flat types", types, key="ex_types", placeholder=explorer.ALL_TYPES)
trend = trend_cached(tuple(picked))
st_echarts(explorer.trend_option(trend, axis_formatter=MONEY_K, tooltip_formatter=MONEY),
           height="440px", key="ex_trend")
explain("<b>What this shows:</b> the typical (median) resale price in each month, "
        f"{trend['periods'][0]} to {trend['periods'][-1]}. Drag the handles of the slider under "
        "the chart to zoom into a period, then drag the shaded window to move along time. "
        "Pick flat types to compare them; a gap in a line means no sales of that type in that "
        "month. The median moves partly because the <b>mix</b> of flats sold changes over time.")

# b. heatmap
st.markdown("### Price per sqm by town and flat type")
heat_year = st.selectbox("Year", years, index=years.index(default_year), key="ex_heat_year",
                         format_func=year_label)
heat = heatmap_cached(int(heat_year))
if heat["cells"]:
    st_echarts(explorer.heatmap_option(heat, tooltip_formatter=heat_tip(heat["towns"],
                                                                        heat["flat_types"])),
               height=f"{max(420, 24 * len(heat['towns']) + 130)}px", key="ex_heat")
    explain(f"<b>What this shows:</b> the median price per square metre in {heat_year} for "
            "every town and flat type. <b>Darker = more expensive per sqm.</b> Towns are sorted "
            "from most expensive (top) to least. An empty cell means no sales of that type in "
            "that town. Cells with fewer than 30 sales are less reliable (see the tooltip). "
            "The colour scale covers the middle 90% of cells, so the few most expensive cells "
            f"(up to ${heat['max']:,}/sqm) show at the darkest shade. Drag the colour scale "
            "handles to highlight a price range.")
else:
    st.info("No sales in this year.")

# c. town ranking
st.markdown("### Town ranking")
c1, c2 = st.columns(2)
rank_year = c1.selectbox("Year", years, index=years.index(default_year), key="ex_rank_year",
                         format_func=year_label)
rank_type = c2.selectbox("Compare within", [explorer.ALL_TYPES] + types,
                         index=([explorer.ALL_TYPES] + types).index("4 ROOM")
                         if "4 ROOM" in types else 0, key="ex_rank_type")
rank = ranking_cached(int(rank_year), rank_type)
if rank["towns"]:
    opt = explorer.ranking_option(rank, axis_formatter=MONEY_K, label_formatter=BAR_LABEL)
    opt["tooltip"]["formatter"] = BAR_TIP
    st_echarts(opt, height=f"{max(360, 24 * len(rank['towns']) + 80)}px", key="ex_rank")
    explain(f"<b>What this shows:</b> towns ranked by median price per sqm in {rank_year} "
            f"({rank_type.lower()}). Comparing within one flat type is fairer, because towns "
            "sell different mixes of flats. <b>Light bars</b> have fewer than 30 sales, so their "
            "median is less reliable. Location here is town level only.")
else:
    st.info("No sales for this combination. Choose another year or flat type.")

st.caption("Source: HDB resale data via data.gov.sg (Singapore Open Data Licence v1.0). "
           "Charts: Apache ECharts via streamlit-echarts.")
