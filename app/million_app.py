"""Million-dollar flats: count over time and a map by town.

Reads one small summary file (hdb.summaries) and the shared map, never the full sales table.
"""

from __future__ import annotations

import page_ui as ui
import plotly.express as px
import shared_data
import streamlit as st
import theme

from hdb import eda
from hdb import summaries as S
from hdb.estimator import display_name

st.set_page_config(page_title="HDB Intelligence · Million-dollar flats", page_icon="💎",
                   layout="wide")

data = shared_data.summary(S.MILLION)
latest = data["month"].max()
years = S.million_by_year(data)


def year_label(year: int) -> str:
    done = bool(years.set_index("year").loc[year, "is_complete"])
    return str(year) if done else f"{year} (Jan–{latest:%b})"


HEAD = ui.header("Million-dollar flats",
                 f"See how many flats sold for $1,000,000 or more, and where, up to "
                 f"{latest:%B %Y}", "million",
                 has_figure=True)
RAIL, BOARD = ui.side_by_side()
last, before = years.iloc[-1], years.iloc[-2]
ui.figure(HEAD, f"Sold in {year_label(int(last['year']))}", f"{last['million_sales']:,.0f}",
          f"{last['share_pct']:.1f}% of all resales")

towns = sorted(data["town"].unique())
with ui.filters(RAIL, "Choose a year, town and measure"):
    measure = st.radio("Show", ["Number of sales", "Share of all resales"], key="measure")
    town = st.selectbox("Town, for the yearly chart", [S.ALL, *towns], key="town",
                        format_func=lambda t: "All towns" if t == S.ALL else display_name(t))
    year = st.selectbox("Year, for the map and the list", [int(y) for y in years["year"]][::-1],
                        key="year", format_func=year_label)
ui.side_note(RAIL, f"**{before['million_sales']:,.0f}** in {year_label(int(before['year']))}, "
             f"{before['share_pct']:.1f}% of all resales",
             f"**{years['million_sales'].sum():,}** since {int(years['year'].min())}. No sale "
             "reached \\$1,000,000 before that year")

col, unit = (("million_sales", "") if measure == "Number of sales" else ("share_pct", "%"))
trend = years if town == S.ALL else S.million_by_year(data[data["town"] == town])
trend = trend.assign(label=[year_label(int(y)) for y in trend["year"]],
                     period=years.set_index("year")["is_complete"].reindex(
                         trend["year"]).map({True: "Full year", False: "Incomplete"}).to_numpy())
fig = px.bar(trend, x="label", y=col, color="period", text=col,
             color_discrete_map={"Full year": theme.c("accent"),
                                 "Incomplete": theme.c("accent_soft")},
             hover_data={"million_sales": ":,", "total_sales": ":,", "share_pct": ":.2f",
                         "period": False, "label": False},
             labels={"label": "Year", "million_sales": "Million-dollar sales",
                     "total_sales": "All resales", "share_pct": "Share (%)"})
fig.update_traces(texttemplate="%{text:,.0f}" if col == "million_sales" else "%{text:.1f}%",
                  textposition="outside", cliponaxis=False)
fig.update_xaxes(type="category", categoryorder="array", categoryarray=trend["label"].tolist())
fig.update_yaxes(ticksuffix=unit)
with BOARD, ui.cell("years"):
    st.markdown("### Million-dollar flats each year")
    full_years = trend[trend["period"] == "Full year"]
    if not full_years.empty:
        first, final = full_years.iloc[0], full_years.iloc[-1]
        ui.takeaway(
            (f"{final['million_sales']:,.0f} flats" if col == "million_sales" else
             f"{final['share_pct']:.1f}% of resales") + f" reached $1,000,000 in "
                                                        f"{final['year']:.0f}, "
            + (f"compared with {first['million_sales']:,.0f}" if col == "million_sales" else
               f"compared with {first['share_pct']:.1f}%") + f" in {first['year']:.0f}.")
    ui.show(fig, 380, key="trend")
    ui.explain("Resale means a flat sold by its owner, not new from HDB. The faded bar is a year "
               "that "
               "is not complete yet, so do not compare its count with full years.")

by_town = S.million_by_town(data, year)
leader = by_town.sort_values(col).iloc[-1]
where = (f"In {year_label(year)}, {display_name(leader['town'])} had the "
         + (f"most: {leader['million_sales']:,.0f} flats." if col == "million_sales" else
               f"highest share: {leader['share_pct']:.1f}% of its resales."))
with BOARD:
    with ui.pair("a", [1.25, 1]) as (left, right):
        with ui.cell("map", left):
            st.markdown("### Where they sold")
            ui.takeaway(where)
            areas = eda.planning_area_values(
                by_town.rename(columns={"total_sales": "transactions"}), col)
            label = "Million-dollar sales" if col == "million_sales" else "Share of all resales (%)"
            fig = px.choropleth_map(
                areas, geojson=shared_data.planning_areas(), locations="planning_area",
                featureidkey="properties.PLN_AREA_N", color=col, hover_name="town",
                hover_data={"planning_area": False, "transactions": ":,",
                            col: ":," if col == "million_sales" else ":.1f"},
                color_continuous_scale=theme.c("scale"), map_style=theme.c("map_style"),
                center={"lat": 1.355, "lon": 103.82}, zoom=9.3, opacity=0.8,
                labels={col: label, "transactions": "All resales"})
            fig.update_layout(coloraxis_colorbar=dict(orientation="h", y=-0.02, yanchor="top",
                                                      thickness=10, len=0.9, title=""))
            st.markdown(f"**{label} on the map, {year_label(year)}**")
            ui.show(fig, 480, key="map")
            ui.explain(f"{theme.c('more')} means more. Uncoloured areas had no resales. "
                       "Kallang/Whampoa "
                       "and Central Area each cover several map areas, so their shape is "
                       "approximate.")
        with ui.cell("towns", right):
            bar = by_town[by_town["million_sales"] > 0].sort_values(col).assign(
                name=lambda d: d["town"].map(display_name))
            fig = px.bar(bar, x=col, y="name", orientation="h", text=col,
                         color_discrete_sequence=[theme.c("accent")],
                         hover_data={"million_sales": ":,", "total_sales": ":,",
                                     "share_pct": ":.1f", "name": False},
                         labels={"name": "Town", "million_sales": "Million-dollar sales",
                                 "total_sales": "All resales", "share_pct": "Share (%)"})
            fig.update_traces(texttemplate="%{text:,.0f}" if col == "million_sales"
                              else "%{text:.1f}%", textposition="outside", cliponaxis=False)
            fig.update_xaxes(ticksuffix=unit, range=[0, bar[col].max() * 1.15])
            st.markdown(f"**{label} in each town, {year_label(year)}**")
            ui.show(fig, max(220, 90 + 21 * len(bar)), key="bars")
    with ui.cell("care"):
        ui.note("<b>Prices are not adjusted for inflation.</b> $1,000,000 bought more in earlier "
                "years, "
                "so part of the rise is prices going up in general. A higher count does not mean "
                "most "
                "flats cost this much: see the share of all resales.", "caution")
