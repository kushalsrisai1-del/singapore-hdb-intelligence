"""Affordability: which towns and flat types fit a budget, from recent sales.

Reads one small summary file (hdb.summaries), never the full sales table.
"""

from __future__ import annotations

import page_ui as ui
import plotly.express as px
import shared_data
import streamlit as st

from hdb import summaries as S
from hdb.estimator import display_name

st.set_page_config(page_title="HDB Intelligence · Affordability", page_icon="💰", layout="wide")

FITS_PCT = 50  # a group "fits" when at least half of its recent sales were within the budget

bands = shared_data.summary(S.AFFORDABILITY)
latest = shared_data.latest_summary_month()

ui.header("Affordability", f"12 MONTHS TO {latest:%b %Y}".upper(),
          "Enter a budget to see which towns and flat types fit, based on recent resale prices.")

left, right = st.columns([1, 2])
budget = left.number_input("Your budget (SGD)", min_value=200_000, max_value=2_000_000,
                           value=600_000, step=S.BAND_SIZE, key="budget",
                           help="Moves in steps of $5,000. Other amounts are rounded down.")
budget = int(budget) // S.BAND_SIZE * S.BAND_SIZE
types = sorted(bands["flat_type"].unique())
chosen = right.multiselect("Flat types", types, key="types", format_func=display_name,
                           placeholder="All flat types")

table = S.within_budget(bands, budget)
if chosen:
    table = table[table["flat_type"].isin(chosen)]
fits = table[table["share_pct"] >= FITS_PCT]

a, b, c = st.columns(3)
ui.kpi(a, "Budget", f"${budget:,.0f}", "price only")
ui.kpi(b, "Town and flat type pairs that fit", f"{len(fits)} of {len(table)}",
       "at least half of recent sales within budget")
ui.kpi(c, "Recent sales within budget",
       f"{table['sales_within'].sum() / table['sales'].sum() * 100:.0f}%",
       f"{table['sales_within'].sum():,} of {table['sales'].sum():,} sales")

if fits.empty:
    st.info("No town and flat type had at least half of its recent sales within this budget. "
            "Try a higher budget or other flat types. The chart below still shows where some "
            "sales were within it.")

grid = table.pivot(index="town", columns="flat_type", values="share_pct")
grid = grid.loc[grid.mean(axis=1).sort_values(ascending=False).index]
sales = table.pivot(index="town", columns="flat_type", values="sales").reindex(
    index=grid.index, columns=grid.columns)
median = table.pivot(index="town", columns="flat_type", values="median_price").reindex(
    index=grid.index, columns=grid.columns)
SHORT = {"EXECUTIVE": "Exec", "MULTI-GENERATION": "Multi"}  # headings must fit a phone
fig = px.imshow(grid.to_numpy(),
                x=[SHORT.get(t, t.replace(" ROOM", "R")) for t in grid.columns],
                y=[display_name(t) for t in grid.index], zmin=0, zmax=100, aspect="auto",
                color_continuous_scale=["#f8fafc", "#99f6e4", "#0f766e"], text_auto=".0f")
fig.update_traces(
    customdata=[[[s, m] for s, m in zip(rs, rm, strict=True)]
                for rs, rm in zip(sales.to_numpy(), median.to_numpy(), strict=True)],
    hovertemplate="<b>%{y}</b> · %{x}<br>%{z:.0f}% of sales within budget"
                  "<br>Median price $%{customdata[1]:,.0f}<br>%{customdata[0]} sales"
                  "<extra></extra>", xgap=2, ygap=2)
fig.update_layout(coloraxis_showscale=False)
fig.update_xaxes(side="top")
st.markdown("### Share of recent sales within your budget")
ui.show(fig, 120 + 26 * len(grid), key="grid")
ui.explain("Each number is the percentage of sales in the last 12 months at or below your "
           "budget. Darker means more choice. Blank means no sales. 3R means 3 Room, Exec means "
           "Executive and Multi means Multi-Generation.")

st.markdown("### Towns and flat types that fit")
if not fits.empty:
    shown = fits.assign(
        town=fits["town"].map(display_name), flat_type=fits["flat_type"].map(display_name),
        reliable=fits["low_sample"].map({True: "Few sales: less reliable", False: ""}))
    st.dataframe(
        shown[["town", "flat_type", "median_price", "share_pct", "sales", "reliable"]],
        hide_index=True, width="stretch", column_config={
            "town": "Town", "flat_type": "Flat type",
            "median_price": st.column_config.NumberColumn("Median price", format="$%,.0f"),
            "share_pct": st.column_config.NumberColumn("Within budget", format="%.0f%%"),
            "sales": st.column_config.NumberColumn("Sales, 12 months", format="%,d"),
            "reliable": "Note"})
ui.note("<b>What this does not include:</b> grants, loan limits, stamp duty, agent fees, "
        "renovation and who may buy a flat under HDB's rules. It shows past prices, not flats "
        "for sale now, and it is not financial advice. Older flats with less lease left are "
        "often cheaper, so check the remaining lease.", "caution")
