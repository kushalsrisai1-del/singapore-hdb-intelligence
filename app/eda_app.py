"""Price trends: how HDB resale prices have changed, with filters that change every chart.

Page of the public app (also runnable on its own):
    streamlit run app/eda_app.py

Work on the full sales table is done in shared_data.py, one visitor at a time, and only the
small answers are kept. The parts under "Look closer" are worked out when they are opened.
"""

from __future__ import annotations

import json

import charts
import notices
import numpy as np
import page_ui as ui
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shared_data
import streamlit as st
import theme
import words
from page_ui import money
from streamlit_echarts import Map, st_echarts

from hdb import config, eda, summaries
from hdb.estimator import display_name

st.set_page_config(page_title="HDB Intelligence · Price trends", page_icon="🏢", layout="wide")

TEAL, AMBER, SLATE, RED = (theme.c(k) for k in ("accent", "second", "muted", "bad"))
FLAT_TYPE_ORDER = theme.FLAT_TYPE_ORDER
FLAT_COLORS = theme.flat_colors()
MAIN_TYPES = ["3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE"]
DOLLARS = "Singapore dollars"
PER_SQM = "Price per square metre"
SIMILAR = "Similar flats"
SGD = {"tickprefix": "$", "tickformat": ",.0f"}
CLOSER = ["One line per flat type", "Towns over time", "What affects price", "Checking the data",
          "Method and limits"]
show = theme.show


def long_month(m: str) -> str:
    """'2026-11' -> 'November 2026'."""
    return f"{pd.Timestamp(m):%B %Y}"


def versus(pct: float) -> str:
    """'about 6% less than', used as '... sold for about 6% less than similar flats'."""
    if abs(pct) < 0.5:
        return "about the same as"
    return f"about {abs(pct):.0f}% {'more' if pct > 0 else 'less'} than"


def heading(text: str, anchor: str, sentence: str = "") -> None:
    st.html(f'<h2 id="{anchor}">{text}</h2>'
            + (f'<p class="sub">{sentence}</p>' if sentence else ""))


# ---------------------------------------------------------------- header and choices

HEAD = ui.header("Price trends", "See how HDB resale prices have changed since 1990", "trends",
                 "market",
                 has_figure=True)
RAIL, BOARD = ui.side_by_side()
quality = json.loads((config.REPORTS_DIR / "data_quality.json").read_text("utf-8"))
facts = shared_data.table_facts()
MIN_YEAR, MAX_YEAR = facts["years"][0], facts["years"][-1]
DEFAULTS = {"f_years": (MIN_YEAR, MAX_YEAR), "f_types": [], "f_towns": []}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_filters() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


@st.fragment  # changing the view on a phone needs no work on the server
def phone_views() -> None:
    with st.container(key="ptab"):
        st.segmented_control("View", ["Prices", "Towns", "Flat types", "Index"], default="Prices",
                             required=True, label_visibility="collapsed", width="stretch",
                             key="phone_view")


with RAIL:
    phone_views()
with ui.filters(RAIL, "Filter years, types and towns"):
    years = tuple(st.slider("Years", MIN_YEAR, MAX_YEAR, key="f_years"))
    flat_types = st.multiselect("Flat types", FLAT_TYPE_ORDER, key="f_types",
                                placeholder="All flat types", format_func=display_name)
    towns = st.multiselect("Towns", facts["towns"], key="f_towns", placeholder="All towns",
                           format_func=display_name)
    st.button("Show everything again", on_click=reset_filters, width="stretch")
ui.links(RAIL, [("prices", "Prices"), ("towns", "Towns"), ("types", "Flat types"),
                ("index", "Index"), ("closer", "Look closer")])
coverage = quality["coverage"]
ui.side_note(RAIL, f"{quality['rows']:,} official sales, {long_month(coverage['first_month'])} to "
             f"{long_month(coverage['last_month'])}, from data.gov.sg")

CHOICE = (years, tuple(sorted(towns)), tuple(sorted(flat_types)))
if not shared_data.sales_count(CHOICE):
    BOARD.container(key="sec_empty").warning(
        "No sales match your choices. Pick more years or press **Show everything again**.")
    notices.stop_page()

yearly = shared_data.trend(CHOICE, "Y")
complete = yearly[yearly["is_complete"]]
last = (complete if len(complete) else yearly).iloc[-1]
last_year = int(last["period"])
before = yearly.loc[yearly["period"] == str(last_year - 1), "median_price"]
ui.figure(HEAD, f"Median price in {last_year}" + ("" if len(complete) else " so far"),
          money(last["median_price"]),
          f"{(last['median_price'] / before.iloc[0] - 1) * 100:+.1f}% compared with "
          f"{last_year - 1}" if len(before) else "")

# ---------------------------------------------------------------- prices


def reading_notes() -> str:
    """What to know when reading the chart, for the chosen years."""
    notes = ["Above the line: median price (half sold for more, half for less).",
             "Below the line: flats sold."]
    if years[1] > facts["last_month"].year or not yearly["is_complete"].iloc[-1]:
        names = " and ".join(f"{pd.Timestamp(m):%B}" for m in coverage["partial_months"])
        notes.append(f"{yearly['period'].iloc[-1]} is dotted because " + (
            f"{names} is still being recorded." if names else "it is not complete yet."))
    if years[0] < 2012 <= years[1]:
        notes.append("From March 2012, sales are dated when they were recorded.")
    if years[1] > years[0]:
        notes.append("Prices are not adjusted for inflation.")
    return " ".join(notes)


with BOARD:
    with st.container(key="hill"):
        with st.container(key="hill_ctl"):
            title, a, b = st.columns([1.7, 1.05, 1.45])
            title.html('<h2 id="prices">How have prices changed?</h2>')
            freq = a.segmented_control("Show by", ["Year", "Quarter", "Month"], default="Year",
                                       label_visibility="collapsed", key="ov_freq") or "Year"
            metric = b.segmented_control("Show", ["Median price", PER_SQM],
                                         default="Median price", label_visibility="collapsed",
                                         key="ov_metric") or "Median price"
        column = "median_price" if metric == "Median price" else "median_psm"
        with st.container(key="hillbox"):
            st_echarts(charts.hill(shared_data.trend(CHOICE, freq[0]), yearly, column,
                                   yearly_bars=freq == "Year"),
                       height="max(320px, calc(var(--vh) - 3.75rem - var(--head) - 142px))",
                       key="hillchart")
    with st.container(key="note"):
        st.html(f'<p class="small">{reading_notes()}</p>')
        monthly = shared_data.summary(summaries.MONTHLY)
        sentences = summaries.monthly_sentences(monthly)
        if sentences:
            text = "".join("<li>" + s.replace("**", "") + "</li>" for s in sentences)
            st.html(f'<div class="brief"><h2>{monthly["month"].max():%B %Y} in brief</h2>'
                    f"<ul>{text}</ul></div><p class=\"small\">All towns and flat types. Written by "
                    "fixed rules from official sales, no AI. The median price can move because "
                    "different flats were sold, not only because prices changed.</p>")

# ---------------------------------------------------------------- towns


def town_rows(groups: pd.DataFrame, middle: float) -> str:
    """One bar per town, from the middle price of all flats to the town's own price."""
    low, high = groups["median_psm"].min(), groups["median_psm"].max()
    spread = max(high - low, 1)
    zero = min(max((middle - low) / spread, 0), 1)
    rows = ""
    for i, r in enumerate(groups.itertuples()):
        place = (r.median_psm - low) / spread
        rows += (f'<div class="tw {"on" if i in (0, len(groups) - 1) else ""}">'
                 f"<span>{display_name(r.town)}</span>"
                 f'<div class="t" style="--z: {zero:.4f}; --l: {min(place, zero):.4f}; '
                 f'--w: {abs(place - zero):.4f}"><i class="{"" if place >= zero else "b"}"></i>'
                 f"</div><b>{money(r.median_psm)}</b></div>")
    return (f'<div class="th"><p style="margin: 0"></p><div style="--z: {zero:.4f}"><span>'
            f'All flats {money(middle)}</span></div></div><div class="num">{rows}</div>')


with BOARD:
    with ui.cell("town"):
        groups = shared_data.year_groups(CHOICE, last_year, "town")
        prices = shared_data.year_prices(CHOICE, last_year)
        top, bottom = groups.iloc[0], groups.iloc[-1]
        heading("Which towns cost the most?", "towns",
                f"In {last_year}, {display_name(top['town'])} had the highest median price per "
                f"square metre ({money(top['median_psm'])})"
                + (f" and {display_name(bottom['town'])} the lowest "
                   f"({money(bottom['median_psm'])})" if len(groups) > 1 else ""))
        a, b = st.columns([1.85, 1], gap=None)
        with a.container(key="mapbox"):
            st_echarts(charts.psm_map(groups), map=Map("hdb_towns", shared_data.town_areas()),
                       height="clamp(215px, 26.5vw, 600px)", key="town_map")
        b.html(town_rows(groups, prices["median_psm"]))
        few = [display_name(t) for t in groups.loc[groups["low_sample"], "town"]]
        if few:
            st.html(f'<p class="small">Fewer than {eda.MIN_GROUP_SIZE} sales, so less reliable: '
                    f"{', '.join(few)}.</p>")

# ---------------------------------------------------------------- flat types and index


def short_price(v: int) -> str:
    return f"${v // 1000}k" if v < 1_000_000 else f"${v / 1e6:.1f}m"


def price_shapes(by_type: dict, types: list[str]) -> go.Figure:
    """One shape per flat type: taller means more flats sold at that price."""
    fig, medians = go.Figure(), {t: float(np.median(by_type[t])) for t in types}
    top = max(1_400_000, int(-(-max(medians.values()) // 200_000) + 1) * 200_000)
    edges = np.arange(0, top + 100_001, 20_000)
    colours = theme.c("shapes")[-len(types):]
    shapes = []
    for i, t in enumerate(types):
        base = len(types) - 1 - i
        count, _ = np.histogram(by_type[t], edges)
        count = np.convolve(count, [0.25, 0.5, 0.25], "same")
        count = count / max(count.max(), 1e-9) * 1.45
        middle, some = (edges[:-1] + edges[1:]) / 2, count > 0.004
        x, y = middle[some], count[some]
        if len(x):
            shapes.append(go.Scatter(
                x=np.r_[x[0], x, x[-1]], y=np.r_[base, base + y, base], mode="lines",
                fill="toself", fillcolor=colours[i], hoverinfo="skip",
                line=dict(color=theme.c("bg"), width=2, shape="spline", smoothing=0.6)))
    fig.add_traces(shapes)  # the top one first, so each shape stands in front of the one above
    for i, t in enumerate(types):
        base, left = len(types) - 1 - i, medians[t] > 600_000
        fig.add_shape(type="line", x0=medians[t], x1=medians[t], y0=base, y1=base + 0.34,
                      line=dict(color=theme.c("bg"), width=3))
        fig.add_annotation(x=0 if left else 1, xref="paper", y=base, yanchor="bottom", yshift=2,
                           align="left" if left else "right", showarrow=False,
                           text=f"{display_name(t)}<br><b>{money(medians[t])}</b>",
                           xanchor="left" if left else "right",
                           font=dict(size=17, color=theme.c("text")))
        fig.add_shape(type="line", xref="paper", x0=0, x1=1, y0=base, y1=base, layer="below",
                      line=dict(color=theme.c("line"), width=1))
    theme.style(fig, 380, legend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=8, b=0))
    fig.update_yaxes(visible=False, range=[-0.35, len(types) + 0.5], title="Flat type")
    lowest = min(np.quantile(by_type[t], 0.01) for t in types)
    start = 140_000 if lowest >= 140_000 else 0
    ticks = list(range(200_000, top + 1, 200_000))
    fig.update_xaxes(tickvals=ticks, ticktext=[short_price(v) for v in ticks], tickangle=0,
                     range=[start, top], title=f"Price ({DOLLARS})", tickfont_size=15,
                     title_font_size=15, showgrid=False)
    return fig


def index_lines(q: pd.DataFrame) -> go.Figure:
    both = q.dropna(subset=["rpi_rebased"])
    fig = go.Figure()
    fig.add_scatter(x=q["period_start"], y=q["rpi_rebased"], name="HDB’s index",
                    line=dict(color=theme.c("below"), width=3), hovertemplate="%{y:.0f}")
    fig.add_scatter(x=both["period_start"], y=both["psm_rebased"], name="Our price",
                    line=dict(color=TEAL, width=4), fill="tonexty", fillcolor=theme.c("sky"),
                    hovertemplate="%{y:.0f}")
    theme.style(fig, 300, legend=False)
    fig.update_layout(hovermode="x unified", margin=dict(l=0, r=8, t=16, b=0), font_size=15)
    fig.update_xaxes(showgrid=False, tickfont_size=15, title="",
                     range=[q["period_start"].iloc[0], both["period_start"].iloc[-1]])
    fig.update_yaxes(title="Price level (start = 100)", tickfont_size=15, title_font_size=15,
                     nticks=6)
    if q["period_start"].iloc[0].year < 2015:
        for y, colour, at, text in ((178, theme.c("below"), "2021-03-01", "HDB’s index"),
                                    (148, TEAL, "2022-10-01", "Our price")):
            fig.add_annotation(x=pd.Timestamp(at), y=y, text=f"<b>{text}</b>", showarrow=False,
                               xanchor="right" if y > 160 else "left",
                               font=dict(color=colour, size=16))
    else:  # a shorter time: the places above would not fit the lines
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.02, x=0,
                                                       yanchor="bottom", title_text=""))
    return fig


def plain_chart(fig: go.Figure, key: str) -> None:
    """A chart that already has its final look."""
    st.plotly_chart(fig, theme=None, width="stretch", key=key,
                    config={"displayModeBar": False, "displaylogo": False})


with BOARD, ui.pair("a", [1.15, 1]) as (left, right):
    with ui.cell("types", left):
        by_type = prices["prices"]
        solid = [t for t in FLAT_TYPE_ORDER if len(by_type.get(t, ())) >= eda.MIN_GROUP_SIZE
                 and t != "MULTI-GENERATION"]
        if solid:
            best = max(solid, key=lambda t: np.median(by_type[t]))
            heading("What does each flat type cost?", "types",
                    f"{display_name(best)} flats cost the most: the median price was "
                    f"{money(np.median(by_type[best]))} in {last_year}")
            plain_chart(price_shapes(by_type, solid), "type_shapes")
            rare = [display_name(t) for t in FLAT_TYPE_ORDER if t not in solid
                    and (not flat_types or t in flat_types)]
            st.html('<p class="small">Each shape shows where the prices were: taller means more '
                    "flats sold at that price. The mark and the number show the median price."
                    + (f" {' and '.join(rare)} had too few sales to compare fairly." if rare
                       else "") + "</p>")
        else:
            heading("What does each flat type cost?", "types")
            st.info("Too few sales for this choice to compare flat types fairly.")
    with ui.cell("idx", right):
        q = shared_data.against_index(max(2009, min(years[0], 2024)))
        end, since = q.dropna(subset=["rpi_rebased"]).iloc[-1], q["period"].iloc[0][:4]
        heading("Do our prices match HDB’s official index?", "index",
                "The two lines follow a similar path, which is a good sign that our data is sound")
        st.html(f'<div class="pair num"><b style="color: var(--accent)">'
                f"{end['psm_rebased'] - 100:+.0f}%</b><span>our median price per square metre "
                f'since {since}</span><b style="color: var(--below)">'
                f"{end['rpi_rebased'] - 100:+.0f}%</b><span>HDB’s Resale Price Index since "
                f"{since}</span></div>")
        plain_chart(index_lines(q), "index_lines")
        st.html('<p class="small">HDB’s index allows for the different kinds of flats sold, and '
                "our median price does not. This chart always uses all towns and flat types.</p>")

# ---------------------------------------------------------------- look closer

full_years = [int(p) for p in complete["period"]]


def type_lines() -> None:
    a, b = st.columns(2)
    with a:
        st.markdown("### Prices for each flat type")
        trend = shared_data.trend(CHOICE, freq[0], "flat_type")
        trend = trend[trend["flat_type"].astype(str).isin(MAIN_TYPES)]
        done = trend[trend["is_complete"]]
        if not done.empty:
            newest = done[done["period_start"] == done["period_start"].max()]
            top = newest.loc[newest[column].idxmax()]
            ui.takeaway(f"{display_name(top['flat_type'])} flats had the highest "
                        f"{'median price' if column == 'median_price' else PER_SQM.lower()} in "
                        f"{top['period']}: {money(top[column])}.")
        fig = px.line(trend.astype({"flat_type": str}), x="period_start", y=column,
                      color="flat_type", color_discrete_map=FLAT_COLORS,
                      labels={"period_start": "Date", column: f"{metric} ({DOLLARS})",
                              "flat_type": "Flat type"})
        fig.update_yaxes(**SGD)
        show(fig, 400, key="type_lines")
        ui.explain("The buttons at the top of the page choose years, quarters or months, and the "
                   "price or the price per square metre.")
    with b:
        st.markdown("### Which flat types are sold most?")
        mix_table = shared_data.flat_type_mix(CHOICE)
        mix_years = [y for y in full_years if y in mix_table.index]
        if mix_years:
            share = mix_table.loc[mix_years[-1]]
            ui.takeaway(f"{display_name(str(share.idxmax()))} flats made up "
                        f"{share.max() * 100:.0f}% of the flats sold in {mix_years[-1]}, more "
                        "than any other type.")
        mix = mix_table.reset_index().melt(id_vars="year", var_name="flat_type",
                                           value_name="share")
        fig = px.area(mix, x="year", y="share", color="flat_type",
                      category_orders={"flat_type": FLAT_TYPE_ORDER},
                      color_discrete_map=FLAT_COLORS,
                      labels={"share": "Share of flats sold", "year": "Year",
                              "flat_type": "Flat type"})
        fig.update_yaxes(tickformat=".0%")
        show(fig, 400, key="type_mix")
        ui.explain("When more large flats are sold, the overall median price rises even if no "
                   "flat type became more expensive.")
    st.markdown(f"### The numbers for each flat type in {last_year}")
    table = shared_data.year_groups(CHOICE, last_year, "flat_type")
    table["flat_type"] = pd.Categorical(table["flat_type"], FLAT_TYPE_ORDER, ordered=True)
    number = st.column_config.NumberColumn
    st.dataframe(
        table.sort_values("flat_type").drop(columns="low_sample"), hide_index=True,
        width="stretch",
        column_config={
            "flat_type": "Flat type",
            "transactions": number("Flats sold", format="%d"),
            "median_price": number("Median price", format="$%,.0f"),
            "p25_price": number("A quarter sold below", format="$%,.0f"),
            "p75_price": number("A quarter sold above", format="$%,.0f"),
            "median_psm": number("Per square metre", format="$%,.0f"),
            "median_floor_area": number("Median size (square metres)", format="%.0f"),
            "median_remaining_lease": number("Median years left on the lease", format="%.1f"),
        })
    ui.explain("Flat types with very few sales, such as 1 Room and Multi-Generation, are less "
               "reliable.")
    ui.more("<b>Across all the data:</b> prices rose sharply to a peak in 1997, fell about 26% by "
            "2002, doubled between 2006 and 2013, eased about 12% by 2019, then rose about 57% by "
            "2025. Since the middle of 2025, the price per square metre has levelled off. 3 Room "
            "flats fell from 56% of sales in 1990 to 25% in 2025, and 4 Room flats rose from 24% "
            "to 43%.", "More about these charts")


def towns_over_time() -> None:
    a, b = st.columns(2)
    with a:
        st.markdown("### How have prices changed in each town?")
        sold = sorted(shared_data.trend(CHOICE, "Y", "town")["town"].astype(str).unique())
        default = [t for t in ["QUEENSTOWN", "TAMPINES", "WOODLANDS", "PUNGGOL"]
                   if t in sold] or sold[:3]
        pick = st.multiselect("Towns to compare (up to 8)", sold, default=default,
                              max_selections=8, key="town_pick", format_func=display_name)
        tt = shared_data.trend(CHOICE, "Y", "town").astype({"town": str})
        tt = tt[tt["is_complete"] & tt["town"].isin(pick)]
        if not tt.empty:
            newest = tt[tt["period_start"] == tt["period_start"].max()]
            top = newest.loc[newest["median_psm"].idxmax()]
            ui.takeaway(f"Of these towns, {display_name(top['town'])} cost the most in "
                        f"{top['period']}: {money(top['median_psm'])} per square metre.")
            fig = px.line(tt, x="period_start", y="median_psm", color="town", markers=True,
                          labels={"period_start": "Year", "town": "Town",
                                  "median_psm": f"Median price per square metre ({DOLLARS})"})
            fig.for_each_trace(lambda t: t.update(name=display_name(t.name)))
            fig.update_yaxes(**SGD)
            show(fig, 480, key="town_lines")
            ui.explain("Full years only. Newer towns, such as Punggol, appear once they had "
                       "resale flats.")
    with b:
        st.markdown("### Where did prices rise the most?")
        if len(full_years) < 2:
            st.info("Choose at least two full years to compare.")
            return
        g1, g2 = st.columns(2)
        start = g1.selectbox("From", full_years, key="g_from",
                             index=full_years.index(2017) if 2017 in full_years else 0)
        end = g2.selectbox("To", full_years, key="g_to", index=len(full_years) - 1)
        if start >= end:
            st.info("Choose a 'From' year earlier than the 'To' year.")
            return
        rise = shared_data.growth(CHOICE, start, end).sort_values("change_pct")
        if rise.empty:
            st.info("No town had sales in both years.")
            return
        top = rise.iloc[-1]
        ui.takeaway(f"{display_name(top['town'])} had the biggest rise from {start} to {end}: "
                    f"{top['change_pct']:+.0f}% per square metre." if top["change_pct"] > 0 else
                    "The median price per square metre did not rise in any of these towns from "
                    f"{start} to {end}.")
        fig = px.bar(rise.assign(town=rise["town"].map(display_name)), x="change_pct", y="town",
                     orientation="h", color_discrete_sequence=[AMBER],
                     labels={"change_pct": "Change in median price per square metre (%)",
                             "town": "Town"})
        fig.update_xaxes(ticksuffix="%")
        show(fig, 520, legend=False, key="town_rise")
        ui.note("<b>This is not only prices going up.</b> It also reflects <b>which</b> flats "
                "were sold. In towns such as Sembawang and Sengkang, many newer flats came up "
                "for resale, and newer flats sell for more per square metre.", "caution")


NICE = {"resale_price": "Price", "price_per_sqm": "Price per m²", "floor_area_sqm": "Size",
        "storey_mid": "Floor level", "remaining_lease_years": "Years left",
        "lease_commence_year": "Lease began", "year": "Sale year"}


def what_affects_price() -> None:
    found = shared_data.price_drivers(CHOICE, tuple(NICE))
    if found is None:
        st.info("This part uses sales from 2017 onwards. Include 2017 or later in the years you "
                "choose.")
        return
    ui.note("<b>Compared with similar flats</b> means compared with the median flat in the "
            "same town, of the same flat type, sold in the same year. +10% means 10% more per "
            "square metre. Sales from 2017 onwards.")
    a, b = st.columns(2)
    with a:
        st.markdown("### Do higher floors cost more?")
        sp = found["floors"]
        sp = sp[~sp["low_sample"]].assign(
            storey=lambda d: d["storey_range"].astype(str).map(eda.storey_label))
        if not sp.empty:
            top = sp.loc[sp["premium_pct"].idxmax()]
            ui.takeaway(f"Floors {top['storey']} sold for {versus(top['premium_pct'])} "
                        "similar flats, the biggest difference upwards."
                        if top["premium_pct"] > 0 else
                        "No group of floors sold for more than similar flats here.")
        fig = px.bar(sp, x="storey", y="premium_pct", color_discrete_sequence=[TEAL],
                     hover_data={"transactions": ":,"},
                     labels={"storey": "Floors",
                             "premium_pct": "Compared with similar flats (%)",
                             "transactions": "Flats sold"})
        fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor=theme.c("neutral"))
        show(fig, 400, legend=False)
        ui.explain("Groups of floors with fewer than 30 sales are hidden.")
    with b:
        st.markdown("### Do flats with fewer years left cost less?")
        view = st.segmented_control("Compare", [SIMILAR, "All flats"], default=SIMILAR,
                                    key="lease_view") or SIMILAR
        lp = found["lease"]
        lp = lp.assign(band=lp["lease_band"].astype(str).replace("<50", "Under 50"))
        ycol = "premium_pct" if view == SIMILAR else "median_psm"
        low = lp.loc[lp[ycol].idxmin()]
        ui.takeaway(f"{low['band']} years left: "
                    + (f"{versus(low['premium_pct'])} similar flats, the lowest of all groups."
                       if view == SIMILAR else
                       f"{money(low['median_psm'])} per square metre, the lowest of all "
                       "groups."))
        fig = px.bar(lp, x="band", y=ycol,
                     color_discrete_sequence=[TEAL if ycol == "premium_pct" else SLATE],
                     hover_data={"transactions": ":,"},
                     labels={"band": "Years left on the lease", "transactions": "Flats sold",
                             ycol: "Compared with similar flats (%)" if ycol == "premium_pct"
                             else f"{PER_SQM} ({DOLLARS})"})
        if ycol == "premium_pct":
            fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor=theme.c("neutral"))
        else:
            fig.update_yaxes(**SGD)
        show(fig, 352, legend=False)
        ui.explain(f"{words.LEASE} In older towns the median flat is old too, so this chart "
                   "makes the gap look smaller than it is. The <b>Lease left on a flat</b> "
                   "page compares every group with flats that have 90 or more years left.")
    ui.more("<b>Across all the data from 2017:</b> floors 1–3 sold for about 6% less than "
            "similar flats, and floors 31–39 for about 30–34% more. Flats with under 50 years "
            "left sold for about 7% less, and flats with 90 or more years left for about 12% "
            "more.<br><br><b>Why 'All flats' can mislead:</b> many old flats with fewer years "
            "left are in expensive central towns, so their location hides the effect of the "
            "lease. Another cause can hide the real pattern.<br><br><b>A pattern is not proof "
            "of the cause.</b> High floors are often in newer, taller blocks, and flats with "
            "fewer years left are older and differ in design and condition. These charts "
            "cannot separate those causes.", "More about these charts")

    a, b = st.columns(2)
    with a:
        st.markdown("### Do bigger flats cost more?")
        ui.takeaway("Bigger flats usually cost more, but flats of the same size can sell for very "
                    "different prices.")
        done = found["complete_years"]
        sc_year = st.selectbox(
            "Year", found["years"], key="sc_year",
            index=found["years"].index(done[-1] if done else found["years"][-1]),
            format_func=lambda y: f"{y}" if y in facts["complete_years"]
            else f"{y} (not complete yet)")
        sm = shared_data.size_sample(CHOICE, sc_year)
        fig = px.scatter(sm, x="floor_area_sqm", y="resale_price", color="flat_type",
                         category_orders={"flat_type": FLAT_TYPE_ORDER},
                         color_discrete_map=FLAT_COLORS, opacity=0.4,
                         hover_data={"town": True, "storey_range": True},
                         labels={"floor_area_sqm": "Size (square metres)",
                                 "resale_price": f"Price ({DOLLARS})", "town": "Town",
                                 "storey_range": "Floors", "flat_type": "Flat type"})
        fig.update_traces(marker=dict(size=4))
        fig.update_yaxes(**SGD)
        show(fig, 460)
        ui.explain(f"Each dot is one sale in {sc_year} (up to 12,000 picked at random). For flats "
                   "of the same size, location, floor level and years left matter more.")
    with b:
        st.markdown("### Which things rise together?")
        corr = found["links"].rename(index=NICE, columns=NICE)
        with_price = corr["Price"].drop(["Price", "Price per m²"]).dropna()
        if not with_price.empty:
            strongest = with_price.abs().idxmax()
            ui.takeaway(f"{strongest} has the strongest link with price: "
                        f"{with_price[strongest]:.2f} on a scale from −1 to +1.")
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=theme.c("diverging"),
                        zmin=-1, zmax=1, aspect="auto",
                        labels={"x": "Detail", "y": "Detail", "color": "Link"})
        show(fig, 480, legend=False)
        ui.explain("+1 means two things always rise together. −1 means one rises when the other "
                   "falls. 0 means no clear link. It shows a pattern, not proof of the cause.")
        ui.more("The full name of this number is Spearman correlation: it checks whether two "
                "things rise and fall in the same order. It uses all the years and towns you "
                "chose, so part of each link comes from prices changing over time and from "
                "differences between towns. Price per m² is the price per square metre.")


def checking_the_data() -> None:
    cov = quality["coverage"]
    lease_cmp = quality["remaining_lease"]["estimate_vs_official_years"]["resale_2017_onwards"]
    unfinished = ", ".join(long_month(m) for m in cov["partial_months"])
    ui.facts([
        ("All sales in our data", f"{quality['rows']:,}",
         f"{long_month(cov['first_month'])} to {long_month(cov['last_month'])}"),
        ("Month still being recorded", unfinished or "none",
         f"{cov['partial_month_rows']:,} sales so far, left out of trends"),
        ("Identical records", f"{quality['warnings']['exact_duplicate_rows']:,}",
         "0.2% of sales, kept and marked"),
        ("Our estimate of years left", f"{lease_cmp['mean_absolute_difference']:.2f} years off",
         "on average, compared with official figures from 2017")])
    ui.explain("This part always shows all the data. Your choices do not change it.")

    a, b = st.columns(2)
    with a:
        st.markdown("### How many sales do we have for each year?")
        per_year = pd.DataFrame(cov["per_year"]).T.reset_index(names="year")
        biggest = per_year.loc[per_year["rows"].astype(int).idxmax()]
        ui.takeaway(f"{biggest['year']} has the most sales in our data: {int(biggest['rows']):,}.")
        per_year["status"] = (per_year["months"].astype(int) == 12).map(
            {True: "All 12 months", False: "Missing months"})
        fig = px.bar(per_year, x="year", y="rows", color="status",
                     color_discrete_map={"All 12 months": TEAL, "Missing months": RED},
                     labels={"rows": "Sales", "year": "Year", "status": ""})
        show(fig, 340)
        ui.note(f"<b>2026 is not complete.</b> December 2026 has {cov['partial_month_rows']:,} "
                "sales so far, and other months of 2026 have about 2,100–2,200, because HDB is "
                "still recording December's sales. We leave December out of all trends.", "caution")
    with b:
        st.markdown("### Why does the count jump in March 2012?")
        ui.takeaway("From March 2012, the month is when a sale was officially recorded. Before "
                    "that, it is when the sale was approved.")
        bd = shared_data.record_date_change()
        bd["date_basis"] = bd["date_basis"].astype(str).map(
            {"approval": "Date approved", "registration": "Date recorded"})
        fig = px.bar(bd, x="month", y="transactions", color="date_basis",
                     color_discrete_map={"Date approved": SLATE, "Date recorded": TEAL},
                     labels={"month": "Month", "transactions": "Flats sold each month",
                             "date_basis": ""})
        show(fig, 340)
        ui.more("The recorded date is a few weeks after the approval. At the change, monthly sales "
                "jump from about 1,650 to 2,180, while the median price hardly moves ($431k and "
                "$441k). So compare the number of sales across this date with care.")
    st.markdown("### Unusual records we checked")
    issues = pd.DataFrame([
        ["Identical records", f"{quality['warnings']['exact_duplicate_rows']:,}",
         "Same month, block, floors, size, design and price. This is possible: identical flats in "
         "one block often sell together.",
         "Kept and marked. We also tested the estimator without them."],
        ["Larger than 300 square metres",
         str(quality["warnings"]["floor_area_outside_25_300_sqm"]),
         "Both are terrace flats in Kallang/Whampoa, a rare HDB home at ground level. The same "
         "blocks have other large homes.", "Real. Kept."],
        ["Years left do not match the year the lease began", "1",
         "Block 37 Teban Gardens Road (January 2025): the lease year says 1981, but the official "
         "years left fit 1966, as in a 2015 sale from the same block.",
         "Probably a mistake in the source. We use the official years left."],
        ["Sold before the lease began", str(quality["warnings"]["sold_before_lease_start"]),
         "Only in 1991–2011, by 1–2 years, when the month was the approval date.",
         "A difference in recording. Kept."],
        ["Unusually high or low prices", "941",
         "About 0.1% of sales. Over half are terrace flats. Most others are 1990s flats of the "
         "Standard or Improved design.", "Possible. Kept."],
    ], columns=["What we checked", "Sales", "What we found", "What we did"])
    st.table(issues.set_index("What we checked"))


def method_and_limits() -> None:
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            ### How we made these charts
            - **Median price, not average.** A few very expensive flats would pull an average up.
            - **Unfinished months are left out** of trends, and years with missing months are
              marked.
            - **Price per square metre** makes flats of different sizes easier to compare.
            - **One year at a time** when we compare towns, flat types or sizes, so old and new
              prices are not mixed.
            - **Similar flats** means the same town, flat type and year.
            - **From 2017 onwards** for floor level and lease, because the records are consistent
              from then.

            ### A pattern is not proof of the cause
            These charts show patterns in past sales. Another cause can hide the real pattern.
            For example, flats with fewer years left can look expensive for their size, because
            many of them are in expensive central towns. Inside one town, they usually cost less.
            """
        )
    with right:
        st.markdown(
            """
            ### What the data cannot tell you
            - **December 2026 is not complete**, so we leave it out of trends.
            - **March 2012:** the recorded date changed, so take care when comparing the number of
              sales before and after.
            - **Prices are not adjusted for inflation.**
            - **Floors come in groups:** 5 floors in part of 2012–2014 and 3 floors at other times.
              The exact floor is not published.
            - **Years left before 2015 are our estimate**, worked out from the year the lease
              began. Compared with official figures from 2015 onwards, it is off by 0.25–0.55
              years on average.
            - **We only know the town**, not the exact address, the distance to a train station or
              what is nearby.
            - **The map shape is approximate** for Kallang/Whampoa and Central Area.
            - **We do not know** a flat's condition or renovation.
            - **Small groups** (fewer than 30 sales) are less reliable and are marked.

            ### Source
            Contains information from the HDB Resale Flat Prices datasets, the HDB Resale
            Price Index and the URA Master Plan 2019 Planning Area Boundary, accessed from
            data.gov.sg, made available under the
            [Singapore Open Data Licence v1.0](https://data.gov.sg/open-data-licence).
            Independent project, not endorsed by any government agency.
            """
        )


with BOARD, ui.cell("closer"):
    st.html('<h2 id="closer">Look closer</h2>')
    parts = st.tabs(CLOSER, key="closer_tab", on_change="rerun")
    for part, draw in zip(parts, (type_lines, towns_over_time, what_affects_price,
                                  checking_the_data, method_and_limits), strict=True):
        if part.open:  # only the open part is worked out
            with part:
                draw()
