"""Lease decay: price per sqm by remaining lease, compared fairly.

Reads one small summary file (hdb.summaries), never the full sales table.
"""

from __future__ import annotations

import page_ui as ui
import plotly.graph_objects as go
import shared_data
import streamlit as st

from hdb import eda
from hdb import summaries as S
from hdb.estimator import display_name

st.set_page_config(page_title="HDB Intelligence · Lease decay", page_icon="⏳", layout="wide")

lease = shared_data.summary(S.LEASE)
latest = shared_data.latest_summary_month()

ui.header("Lease decay", f"2017–{latest:%b %Y}".upper(),
          "How resale prices differ as the remaining lease gets shorter, after allowing for "
          "location, market changes, floor and size.")

# Only flat types with enough 90+ year flats to compare against
usable = [t for t in sorted(lease["flat_type"].unique()) if t != S.ALL and
          lease.loc[lease["flat_type"] == t, "difference_pct"].notna().sum() >= 3]
choice = st.selectbox("Flat type", [S.ALL, *usable], key="flat_type",
                      format_func=lambda t: "All flat types" if t == S.ALL else display_name(t))
d = lease[lease["flat_type"] == choice].set_index("lease_band").reindex(S.LEASE_BANDS)
d = d.iloc[::-1]  # long lease on the left, so reading right means a shrinking lease
shown = d.dropna(subset=["difference_pct"])


def signed(v: float) -> str:
    return "0%" if abs(v) < 0.05 else f"{v:+.1f}%"


picks = [b for b in ("75–79", "60–64", "Under 50") if b in shown.index]
for col, band in zip(st.columns(max(len(picks), 1)), picks, strict=True):
    ui.kpi(col, f"{band} years left", signed(shown.loc[band, "difference_pct"]),
           f"per sqm, against 90+ years · {shown.loc[band, 'sales']:,.0f} sales")

fig = go.Figure(go.Scatter(
    x=shown.index, y=shown["difference_pct"], mode="lines+markers+text",
    text=[signed(v) for v in shown["difference_pct"]],
    textposition=["top right"] * (len(shown) - 1) + ["bottom left"],  # last one stays inside
    cliponaxis=False,
    line=dict(color=ui.TEAL, width=3), marker=dict(size=9), customdata=shown["sales"],
    hovertemplate="<b>%{x} years left</b><br>%{y:+.1f}% per sqm against 90+ years"
                  "<br>%{customdata:,} sales<extra></extra>"))
low, high = shown["difference_pct"].min(), shown["difference_pct"].max()
fig.update_yaxes(ticksuffix="%", title="Price per sqm against 90+ years",
                 range=[low - 5, high + 6])
fig.update_xaxes(title="Years of lease left (shorter to the right)", type="category",
                 range=[-0.4, len(shown) - 0.2])
fig.update_traces(textfont_size=11)
ui.show(fig, 430, key="lease_chart")
ui.explain("Each point compares flats with that much lease left to flats with 90 or more years "
           f"left. Bands with fewer than {eda.MIN_GROUP_SIZE} sales are hidden.")

ui.note("<b>How the comparison is made fair:</b> every sale is compared only with sales in the "
        "<b>same town, flat type and quarter</b>, which removes location and market changes. "
        "The method also allows for floor level and floor area.")
ui.note("<b>This is a pattern, not a forecast.</b> It compares different flats, not the same "
        "flat as it gets older. Flats with less lease are also older, and differ in design, "
        "condition and exact location. Part of the gap may come from those. It does not show "
        "what will happen to the price of one flat.", "caution")

with st.expander("Why is this different from the lease chart on the Market dashboard?"):
    st.markdown(
        "The Market dashboard compares each flat with the **middle flat** of its town, flat type "
        "and year. In an older town that middle flat is also old, so part of the lease effect "
        "is hidden and the gap looks smaller. This page compares every band with flats that "
        "have **90 or more years** left, and also allows for floor and size.")
with st.expander("See the numbers"):
    st.dataframe(d.reset_index()[["lease_band", "difference_pct", "sales"]], hide_index=True,
                 width="stretch", column_config={
                     "lease_band": "Years left",
                     "difference_pct": st.column_config.NumberColumn(
                         "Against 90+ years", format="%.1f%%"),
                     "sales": st.column_config.NumberColumn("Sales", format="%,d")})
