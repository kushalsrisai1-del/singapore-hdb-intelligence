"""Lease left on a flat: price per square metre by years left, compared fairly.

Reads one small summary file (hdb.summaries), never the full sales table.
"""

from __future__ import annotations

import page_ui as ui
import plotly.graph_objects as go
import shared_data
import streamlit as st
import theme
import words

from hdb import eda
from hdb import summaries as S
from hdb.estimator import display_name

st.set_page_config(page_title="HDB Intelligence · Lease left on a flat", page_icon="⏳",
                   layout="wide")

lease = shared_data.summary(S.LEASE)
latest = shared_data.latest_summary_month()

HEAD = ui.header("Lease left on a flat",
                 "See how prices differ when a flat has fewer years left", "lease",
                 has_figure=True)
RAIL, BOARD = ui.side_by_side()

# Only flat types with enough 90+ year flats to compare against
usable = [t for t in sorted(lease["flat_type"].unique()) if t != S.ALL and
          lease.loc[lease["flat_type"] == t, "difference_pct"].notna().sum() >= 3]
with ui.filters(RAIL, "Choose a flat type"):
    choice = st.selectbox("Flat type", [S.ALL, *usable], key="flat_type",
                          format_func=lambda t: "All flat types" if t == S.ALL
                          else display_name(t))
d = lease[lease["flat_type"] == choice].set_index("lease_band").reindex(S.LEASE_BANDS)
d = d.iloc[::-1]  # long lease on the left, so reading right means a shrinking lease
shown = d.dropna(subset=["difference_pct"])


def signed(v: float) -> str:
    return "0%" if abs(v) < 0.05 else f"{v:+.1f}%"


if not shown.empty:
    lowest = shown["difference_pct"].idxmin()
    ui.figure(HEAD, f"{lowest} years left", signed(shown.loc[lowest, "difference_pct"]),
              "per square metre")
ui.side_note(RAIL, words.LEASE)

fig = go.Figure(go.Scatter(
    x=shown.index, y=shown["difference_pct"], mode="lines+markers+text",
    text=[signed(v) for v in shown["difference_pct"]],
    textposition=["top right"] * (len(shown) - 1) + ["bottom left"],  # last one stays inside
    cliponaxis=False,
    line=dict(color=theme.c("accent"), width=3), marker=dict(size=9), customdata=shown["sales"],
    hovertemplate="<b>%{x} years left</b><br>%{y:+.1f}% compared with 90+ years left"
                  "<br>%{customdata:,} sales<extra></extra>"))
low, high = shown["difference_pct"].min(), shown["difference_pct"].max()
fig.update_yaxes(ticksuffix="%", title="Price difference per square metre",
                 range=[low - 5, high + 6])
fig.update_xaxes(title="Years left on the lease (fewer to the right)", type="category",
                 range=[-0.4, len(shown) - 0.2])
fig.update_traces(textfont_size=11)

with BOARD:
    with ui.cell("chart"):
        st.markdown("### How price changes with years left")
        if not shown.empty:
            ui.takeaway(f"Flats with {lowest[0].lower() + lowest[1:]} years left sold for "
                        f"{abs(shown.loc[lowest, 'difference_pct']):.1f}% less per square metre "
                        "than "
                        "similar flats with 90 or more years left.")
        ui.show(fig, 460, key="lease_chart")
        ui.explain("Each point compares flats with that many years left to flats with 90 or more. "
                   "Based on "
                   f"sales from 2017 to {latest:%B %Y}. Groups with fewer than "
                   f"{eda.MIN_GROUP_SIZE} sales "
                   "are hidden.")
        ui.facts([(f"{band} years left", signed(shown.loc[band, "difference_pct"]),
                   f"{shown.loc[band, 'sales']:,.0f} sales")
                  for band in ("75–79", "60–64", "Under 50") if band in shown.index])
    with ui.pair("a") as (left, right):
        with ui.cell("how", left):
            ui.note("<b>How the comparison is made fair:</b> every sale is compared only with "
                    "sales in the "
                    "<b>same town, flat type and three-month period</b>. The method also allows "
                    "for floor "
                    "level and size.")
            with st.expander("Why is this different from the lease chart on Price trends?"):
                st.markdown(
                    "Price trends compares each flat with the **median flat** of its town, flat "
                    "type and "
                    f"year ({words.MEDIAN}). In an older town that median flat is also old, so "
                    "part of the "
                    "gap is hidden. This page compares every group with flats that have **90 or "
                    "more "
                    "years** left, and also allows for floor level and size.")
        with ui.cell("care", right):
            ui.note("<b>This is a pattern, not a forecast.</b> It compares different flats, not "
                    "the same "
                    "flat as it gets older. Flats with fewer years left are also older, and "
                    "differ in "
                    "design, condition and exact location. Part of the gap may come from those. "
                    "It does not "
                    "show what will happen to the price of one flat.", "caution")
            with st.expander("See the numbers"):
                st.dataframe(d.reset_index()[["lease_band", "difference_pct", "sales"]],
                             hide_index=True, width="stretch", column_config={
                                 "lease_band": "Years left",
                                 "difference_pct": st.column_config.NumberColumn(
                                     "Price compared with 90+ years left", format="%.1f%%"),
                                 "sales": st.column_config.NumberColumn("Sales", format="%,d")})
