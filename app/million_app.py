"""Million-dollar flats: count over time and a map by town.

Reads one small summary file (hdb.summaries) and the shared map, never the full sales table.
"""

from __future__ import annotations

import page_ui as ui
import plotly.express as px
import shared_data
import streamlit as st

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


ui.header("Million-dollar flats", f"TO {latest:%b %Y}".upper(),
          "HDB flats resold for $1,000,000 or more: how many, how common, and where.")

last, before = years.iloc[-1], years.iloc[-2]
a, b, c = st.columns(3)
ui.kpi(a, year_label(int(last["year"])), f"{last['million_sales']:,.0f}",
       f"{last['share_pct']:.1f}% of all resales")
ui.kpi(b, year_label(int(before["year"])), f"{before['million_sales']:,.0f}",
       f"{before['share_pct']:.1f}% of all resales")
ui.kpi(c, f"Since {int(years['year'].min())}", f"{years['million_sales'].sum():,}",
       "no sale reached $1,000,000 before that year")

st.markdown("### Over time")
towns = sorted(data["town"].unique())
pick_town, pick_measure = st.columns(2)
town = pick_town.selectbox("Town", [S.ALL, *towns], key="town",
                           format_func=lambda t: "All towns" if t == S.ALL else display_name(t))
measure = pick_measure.segmented_control("Show", ["Number of sales", "Share of all resales"],
                                         default="Number of sales", key="measure") \
    or "Number of sales"
col, unit = (("million_sales", "") if measure == "Number of sales" else ("share_pct", "%"))
trend = years if town == S.ALL else S.million_by_year(data[data["town"] == town])
trend = trend.assign(label=[year_label(int(y)) for y in trend["year"]],
                     period=years.set_index("year")["is_complete"].reindex(
                         trend["year"]).map({True: "Full year", False: "Incomplete"}).to_numpy())
fig = px.bar(trend, x="label", y=col, color="period", text=col,
             color_discrete_map={"Full year": ui.TEAL, "Incomplete": ui.LIGHT_TEAL},
             hover_data={"million_sales": ":,", "total_sales": ":,", "share_pct": ":.2f",
                         "period": False, "label": False},
             labels={"label": "", "million_sales": "Million-dollar sales",
                     "total_sales": "All resales", "share_pct": "Share (%)"})
fig.update_traces(texttemplate="%{text:,.0f}" if col == "million_sales" else "%{text:.1f}%",
                  textposition="outside", cliponaxis=False)
fig.update_xaxes(type="category", categoryorder="array", categoryarray=trend["label"].tolist())
fig.update_yaxes(ticksuffix=unit)
ui.show(fig, 380, key="trend")
ui.explain("The light bar is a year that is not complete yet, so do not compare its count with "
           "full years. The share is easier to compare.")

st.markdown("### By town")
year = st.selectbox("Year", [int(y) for y in years["year"]][::-1], key="year",
                    format_func=year_label)
by_town = S.million_by_town(data, year)
m_left, m_right = st.columns([1.1, 1])
with m_left:
    areas = eda.planning_area_values(
        by_town.rename(columns={"total_sales": "transactions"}), col)
    label = "Million-dollar sales" if col == "million_sales" else "Share of all resales (%)"
    fig = px.choropleth_map(
        areas, geojson=shared_data.planning_areas(), locations="planning_area",
        featureidkey="properties.PLN_AREA_N", color=col, hover_name="town",
        hover_data={"planning_area": False, "transactions": ":,",
                    col: ":," if col == "million_sales" else ":.1f"},
        color_continuous_scale="Tealgrn", map_style="carto-positron",
        center={"lat": 1.355, "lon": 103.82}, zoom=9.3, opacity=0.8,
        labels={col: label, "transactions": "All resales"})
    fig.update_layout(coloraxis_colorbar=dict(orientation="h", y=-0.02, yanchor="top",
                                              thickness=10, len=0.9, title=""))
    ui.show(fig, 480, title=f"{label}, {year_label(year)}", key="map")
    ui.explain("Grey areas have no HDB resales. Kallang/Whampoa and Central Area cover several "
               "planning areas and are shaded on each (approximate).")
with m_right:
    bar = by_town[by_town["million_sales"] > 0].sort_values(col).assign(
        name=lambda d: d["town"].map(display_name))
    fig = px.bar(bar, x=col, y="name", orientation="h", text=col,
                 color_discrete_sequence=[ui.TEAL],
                 hover_data={"million_sales": ":,", "total_sales": ":,", "share_pct": ":.1f",
                             "name": False},
                 labels={"name": "", "million_sales": "Million-dollar sales",
                         "total_sales": "All resales", "share_pct": "Share (%)"})
    fig.update_traces(texttemplate="%{text:,.0f}" if col == "million_sales" else "%{text:.1f}%",
                      textposition="outside", cliponaxis=False)
    fig.update_xaxes(ticksuffix=unit, range=[0, bar[col].max() * 1.15])
    ui.show(fig, max(220, 90 + 21 * len(bar)), title=f"{label}, {year_label(year)}", key="bars")

ui.note("<b>Prices are not adjusted for inflation.</b> $1,000,000 bought more in earlier years, "
        "so part of the rise is general price growth. A higher count does not mean most flats "
        "cost this much: see the share of all resales.", "caution")
