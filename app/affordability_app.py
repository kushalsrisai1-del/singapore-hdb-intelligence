"""What can I afford?: which towns and flat types fit a budget, from recent sales.

Reads one small summary file (hdb.summaries), never the full sales table.
"""

from __future__ import annotations

import page_ui as ui
import plotly.express as px
import shared_data
import streamlit as st
import theme
import words

from hdb import eda
from hdb import summaries as S
from hdb.estimator import display_name

st.set_page_config(page_title="HDB Intelligence · What can I afford?", page_icon="💰",
                   layout="wide")

FITS_PCT = 50  # a group "fits" when at least half of its recent sales were within the budget

bands = shared_data.summary(S.AFFORDABILITY)
latest = shared_data.latest_summary_month()

HEAD = ui.header("What can I afford?",
                 f"See which towns and flat types fit your budget, from sales in the 12 months to "
                 f"{latest:%B %Y}", "afford",
                 has_figure=True)
RAIL, BOARD = ui.side_by_side()
with ui.filters(RAIL, "Your budget and flat types"):
    budget = st.number_input("Your budget in Singapore dollars", min_value=200_000,
                             max_value=2_000_000, value=600_000, step=S.BAND_SIZE, key="budget",
                             help="Moves in steps of $5,000. Other amounts are rounded down.")
    budget = int(budget) // S.BAND_SIZE * S.BAND_SIZE
    types = sorted(bands["flat_type"].unique())
    chosen = st.multiselect("Flat types", types, key="types", format_func=display_name,
                            placeholder="All flat types")

table = S.within_budget(bands, budget)
if chosen:
    table = table[table["flat_type"].isin(chosen)]
fits = table[table["share_pct"] >= FITS_PCT]
ui.figure(HEAD, f"Choices that fit ${budget:,.0f}", f"{len(fits)} of {len(table)}",
          "at least half sold within your budget")
share = table["sales_within"].sum() / table["sales"].sum() * 100
ui.side_note(RAIL, f"**{share:.0f}%** of sales were within your budget: "
             f"{table['sales_within'].sum():,} of {table['sales'].sum():,} sales",
             "The budget is for the flat only")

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
                color_continuous_scale=[theme.c(k) for k in ("surface", "accent_soft", "accent")],
                text_auto=".0f")
fig.update_traces(
    customdata=[[[s, m] for s, m in zip(rs, rm, strict=True)]
                for rs, rm in zip(sales.to_numpy(), median.to_numpy(), strict=True)],
    hovertemplate="<b>%{y}</b> · %{x}<br>%{z:.0f}% of sales within your budget"
                  "<br>Median price $%{customdata[1]:,.0f}<br>%{customdata[0]} sales"
                  "<extra></extra>", xgap=2, ygap=2)
fig.update_layout(coloraxis_showscale=False)
fig.update_xaxes(side="top", showgrid=False, title="Flat type")
fig.update_yaxes(showgrid=False, title="Town")
with BOARD:
    if fits.empty:
        ui.cell("none").info(
            "No town and flat type had at least half of its recent sales within this budget. Try a "
            "higher budget or other flat types. The chart below still shows where some sales were "
            "within it.")
    with ui.pair("a", [1.15, 1]) as (left, right):
        with ui.cell("grid", left):
            st.markdown("### How many flats sold within your budget?")
            easiest = table[table["sales"] >= eda.MIN_GROUP_SIZE].sort_values(
                ["share_pct", "sales"], ascending=False)
            if not easiest.empty:
                e = easiest.iloc[0]
                ui.takeaway(f"{display_name(e['flat_type'])} flats in "
                            f"{display_name(e['town'])} fit best: "
                            f"{e['share_pct']:.0f}% of {e['sales']:,} sales were within your "
                            "budget.")
            ui.show(fig, 150 + 26 * len(grid), key="grid")
            ui.explain("Each number is the percentage of sales at or below your budget. "
                       f"{theme.c('more')} means more choice. Blank means no sales. 3R means 3 "
                       "Room, Exec "
                       "means Executive and Multi means Multi-Generation.")
        with ui.cell("fits", right):
            st.markdown("### Towns and flat types that fit")
            ui.explain(f"Median price: {words.MEDIAN}.")
            if not fits.empty:
                shown = fits.assign(
                    town=fits["town"].map(display_name),
                    flat_type=fits["flat_type"].map(display_name),
                    reliable=fits["low_sample"].map({True: "Few sales: less reliable", False: ""}))
                number = st.column_config.NumberColumn
                st.dataframe(
                    shown[["town", "flat_type", "median_price", "share_pct", "sales", "reliable"]],
                    hide_index=True, width="stretch", height=520, column_config={
                        "town": "Town", "flat_type": "Flat type",
                        "median_price": number("Median price", format="$%,.0f"),
                        "share_pct": number("Within your budget", format="%.0f%%"),
                        "sales": number("Sales in 12 months", format="%,d"),
                        "reliable": "Note"})
            ui.note("<b>What this does not include:</b> grants, loan limits, stamp duty, agent "
                    "fees, "
                    "renovation and who may buy a flat under HDB's rules. It shows past prices, "
                    "not flats "
                    "for sale now, and it is not financial advice. Flats with fewer years left on "
                    "the "
                    "lease are often cheaper, so check the years left.", "caution")
