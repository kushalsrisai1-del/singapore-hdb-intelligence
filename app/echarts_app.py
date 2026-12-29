"""Compare towns: resale prices by town, drawn with Apache ECharts.

Page of the public app (registered in streamlit_app.py). It reuses the shared, cached data
and the EDA helpers; the chart data is prepared by plain functions in `hdb.explorer`.
The partial month is left out, as on the Price trends page.
"""

from __future__ import annotations

import json

import page_ui as ui
import pandas as pd
import shared_data
import streamlit as st
import theme
import words
from streamlit_echarts import JsCode, st_echarts

from hdb import explorer
from hdb.eda import MIN_GROUP_SIZE
from hdb.estimator import display_name

st.set_page_config(page_title="HDB Intelligence · Compare towns", page_icon="✨",
                   layout="wide")

# JavaScript formatters for "$" labels (ECharts runs them in the visitor's browser).
COLORS = {"main": theme.c("accent"), "faint": theme.c("accent_soft"), "other": theme.c("neutral"),
          "line": theme.c("grid"), "label": theme.c("text"), "gap": theme.c("bg"),
          "flats": theme.flat_colors(), "scale": theme.c("scale")}
MONEY = JsCode("function (v) { return v == null ? '–' : "
               "'$' + Math.round(v).toLocaleString('en-SG'); }")
MONEY_K = JsCode("function (v) { return '$' + Math.round(v / 1000) + 'k'; }")
BAR_LABEL = JsCode("function (p) { return '$' + p.value.toLocaleString('en-SG'); }")
BAR_TIP = JsCode(
    "function (ps) { var p = ps[0]; return '<b>' + p.name + '</b><br/>$' + "
    "p.value.toLocaleString('en-SG') + ' per square metre<br/>' + p.data.sales + ' sales' + "
    "(p.data.sales < 30 ? ' (few sales: less reliable)' : ''); }")


def heat_tip(towns: list[str], types: list[str]) -> JsCode:
    return JsCode(
        f"function (p) {{ var towns = {json.dumps(towns)}; var types = {json.dumps(types)}; "
        "var v = p.value; return '<b>' + towns[v[1]] + '</b> · ' + types[v[0]] + "
        "'<br/>$' + v[2].toLocaleString('en-SG') + ' per square metre<br/>' + v[3] + ' sales' + "
        "(v[4] ? ' (few sales: less reliable)' : ''); }")


# ---------------------------------------------------------------- choices

facts = shared_data.table_facts()  # partial month left out
years, default_year = facts["years"], facts["default_year"]
complete, types = facts["complete_years"], facts["flat_types"]


def year_label(y: int) -> str:
    return f"{y}" if y in complete else f"{y} (not complete yet)"


# ---------------------------------------------------------------- page

def flat_name(t: str) -> str:
    return t if t == explorer.ALL_TYPES else display_name(t)


HEAD = ui.header("Compare towns", "See which towns cost more and which cost less", "towns")
with ui.full():
    with ui.pair("a") as (left, right):
        with ui.cell("rank", left):
            # a. town ranking
            st.markdown("### Which towns cost the most?")
            c1, c2 = st.columns(2)
            rank_year = c1.selectbox("Year", years, index=years.index(default_year),
                                     key="ex_rank_year", format_func=year_label)
            rank_type = c2.selectbox("Flat type", [explorer.ALL_TYPES] + types,
                                     index=([explorer.ALL_TYPES] + types).index("4 ROOM")
                                     if "4 ROOM" in types else 0, key="ex_rank_type",
                                     format_func=flat_name)
            rank = shared_data.town_ranking(int(rank_year), rank_type)
            if rank["towns"]:
                top, low = display_name(rank["towns"][-1]), display_name(rank["towns"][0])
                ui.figure(HEAD, f"Highest price per square metre, "
                                f"{rank_year}", f"${rank['values'][-1]:,}", top)
                ui.takeaway(f"In {rank_year}, {top} cost the most (${rank['values'][-1]:,} per "
                            "square metre)"
                            + (f" and {low} the least "
                               f"(${rank['values'][0]:,})." if len(rank["towns"]) > 1
                               else "."))
                opt = explorer.ranking_option(rank, axis_formatter=MONEY_K,
                                              label_formatter=BAR_LABEL,
                                              colors=COLORS)
                opt["tooltip"]["formatter"] = BAR_TIP
                st_echarts(opt, height=f"{max(360, 24 * len(rank['towns']) + 80)}px", key="ex_rank")
                ui.explain(f"Faded bars have fewer than {MIN_GROUP_SIZE} sales, so they are less "
                           "reliable. "
                           "Choosing one flat type is fairer, because towns sell different kinds "
                           "of flats.")
            else:
                st.info("No sales for this choice. Try another year or flat type.")
        with ui.cell("heat", right):
            # b. heatmap
            st.markdown("### Prices by town and flat type")
            heat_year = st.selectbox("Year", years, index=years.index(default_year),
                                     key="ex_heat_year",
                                     format_func=year_label)
            heat = shared_data.town_heatmap(int(heat_year))
            if heat["cells"]:
                solid = [c for c in heat["cells"] if not c[4]] or heat["cells"]
                dear = max(solid, key=lambda c: c[2])
                ui.takeaway(f"In {heat_year}, {display_name(heat['flat_types'][dear[0]])} flats in "
                            f"{display_name(heat['towns'][dear[1]])} had the highest price per "
                            "square metre: "
                            f"${dear[2]:,}.")
                st_echarts(explorer.heatmap_option(heat, tooltip_formatter=heat_tip(heat["towns"],
                                                                                    heat["flat_types"]),
                                                   colors=COLORS),
                           height=f"{max(446, 24 * len(heat['towns']) + 156)}px", key="ex_heat")
                ui.explain(f"{theme.c('more')} means a higher median price per square metre. An "
                           "empty box "
                           "means no sales. Touch or point at a box to see the exact price.")
                ui.more(f"Towns are sorted from the highest price (top) to the lowest. Boxes with "
                        "fewer than "
                        f"{MIN_GROUP_SIZE} sales are less reliable, so the line above the chart "
                        "leaves them "
                        "out when it can. The colours cover the middle 90% of boxes, so a few "
                        "very high "
                        f"prices (up to ${heat['max']:,}) share the last colour. Drag the ends of "
                        "the colour "
                        "bar to show only some prices.")
            else:
                st.info("No sales in this year.")
    with ui.cell("trend"):
        # c. price trend
        st.markdown("### Prices month by month")
        picked = st.multiselect("Flat types", types, key="ex_types", placeholder=explorer.ALL_TYPES,
                                format_func=display_name)
        trend = shared_data.monthly_prices(tuple(picked))
        line = trend["series"][0]
        known = [(p, v) for p, v in zip(trend["periods"], line["values"], strict=True)
                 if v is not None]
        if known:
            who = "flats" if line["name"] == explorer.ALL_TYPES else (
                f"{display_name(line['name'])} flats")
            ui.takeaway(f"The median price of {who} was ${known[0][1]:,} in "
                        f"{pd.Timestamp(known[0][0]):%B %Y} and "
                        f"${known[-1][1]:,} in {pd.Timestamp(known[-1][0]):%B %Y}.")
        st_echarts(explorer.trend_option(trend, axis_formatter=MONEY_K, tooltip_formatter=MONEY,
                                         colors=COLORS),
                   height="460px", key="ex_trend")
        ui.explain("Drag the ends of the bar under the chart to look at a shorter time.")
        ui.more("Choose flat types to compare them. A gap in a line means no sales of that type "
                "in that "
                "month. The median price can also move because different kinds of flats were "
                "sold. From "
                "March 2012 the month is when a sale was officially recorded; before that, it is "
                "when the "
                "sale was approved. The latest month is left out while it is still being recorded.")
        ui.explain(f"Median price: {words.MEDIAN}. {words.PSM} It lets you compare flats of "
                   "different sizes. Prices are not adjusted for inflation.")
