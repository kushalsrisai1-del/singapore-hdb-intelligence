"""Estimate a price: the resale price estimator.

Run from the project root:
    streamlit run app/estimator_app.py --server.port 8504

Uses only the selected 8-input model (reports/selected_model/metadata.json). The model is
never retrained here. Similar sales come from a small summary file, not the full table.
"""

from __future__ import annotations

import calendar
from datetime import date

import notices
import page_ui as ui
import pandas as pd
import streamlit as st
import theme
from page_ui import money

st.set_page_config(page_title="HDB Intelligence · Estimate a price", page_icon="🏠", layout="wide")
notices.render_if_standalone()  # the full app has already drawn them
theme.page("frame", "estimate")
SS = st.session_state

EST = st.container(key="est")
with EST:
    st.html(f'<div class="draw e">{theme.pictures("estimate")}</div>')
    left, right = st.columns([1, 2.05])
    LEFT = left.container(key="est_left")
    LEFT.html('<h1>Estimate a price</h1><p class="lead">Enter a flat’s details to see roughly what '
              f'it could sell for</p><div class="draw p">{theme.pictures("estimate")}</div>')

# The title and picture are on the screen; now load the slower parts
import charts  # noqa: E402
import shared_data  # noqa: E402
import words  # noqa: E402
from streamlit_echarts import st_echarts  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from hdb import config, summaries  # noqa: E402
from hdb import estimator as ES  # noqa: E402
from hdb import explain as X  # noqa: E402
from hdb import features as F  # noqa: E402
from hdb.predict import FlatDetails  # noqa: E402

name = ES.display_name


@st.cache_resource(show_spinner=False)
def load_explainer() -> X.ModelExplainer:
    background = pd.read_parquet(config.REPORTS_DIR / "xai" / "background.parquet")
    return X.ModelExplainer(shared_data.estimator_parts()[0], background)


def floors(storey: str) -> str:
    return "Floors {}–{}".format(*ES.parse_storey_range(storey))


@st.cache_data(show_spinner=False, max_entries=200, ttl=86_400)
def price_steps(flat: FlatDetails) -> tuple[float, pd.DataFrame]:
    """The average estimate and the steps to this flat's price. Slow, so worked out once."""
    model, meta, opts, misses = shared_data.estimator_parts()
    with threadpool_limits(1):  # one flat needs one thread
        found = ES.estimate(model, load_explainer(), flat, shared_data.price_index(), meta, opts,
                            misses)
    return found.base_price, found.steps


model, meta, opts, misses = shared_data.estimator_parts()
today = date.today()

# ================================================================ form

with LEFT, st.container(key="est_form"):
    if "town" not in SS:  # a new visit to this page starts with a new estimate
        SS.pop("result", None)
    SS.setdefault("town", "TAMPINES")
    SS.setdefault("flat_type", "4 ROOM")
    SS.setdefault("storey", "07 TO 09")
    town = st.selectbox("Town", opts.towns, format_func=name, key="town")
    a, b = st.columns(2)
    flat_type = a.selectbox("Flat type", opts.flat_types, format_func=name, key="flat_type")
    designs = opts.models_by_type.get(flat_type, [])
    flat_model = b.selectbox(
        "Flat design", designs, index=designs.index("MODEL A") if "MODEL A" in designs else 0,
        format_func=name, key=f"flat_model_{flat_type}",
        help=f"{words.DESIGN_HELP} Only designs sold as this flat type in 2017–2025 are listed.")
    size = opts.area_stats.loc[flat_type]
    a, b = st.columns(2)
    area = a.number_input(
        "Square metres", min_value=20.0, max_value=400.0, value=float(round(size["median"])),
        step=1.0, format="%.0f", key=f"area_{flat_type}",
        help=f"Typical {flat_type.lower()}: {size['p5']:.0f}–{size['p95']:.0f} square metres.")
    storey = b.selectbox("Floor level", opts.storey_ranges, format_func=floors, key="storey")
    a, b = st.columns(2)
    sale_years = list(range(F.MODEL_START_YEAR, today.year + 1))
    sale_year = a.selectbox("Sale year", sale_years, index=len(sale_years) - 1, key="sale_year")
    last_month = today.month if sale_year == today.year else 12
    month = b.selectbox("Sale month", list(range(1, last_month + 1)), index=last_month - 1,
                        format_func=lambda m: calendar.month_name[m],
                        key=f"sale_month_{sale_year}")
    a, b = st.columns(2, vertical_alignment="bottom")
    lease_start = a.number_input(
        "Year the lease began", min_value=1960, max_value=sale_year,
        value=min(opts.lease_median.get(flat_type, 1995), sale_year), step=1,
        key=f"lease_{flat_type}",
        help="HDB flats come with a 99-year lease. HDB calls this the lease commencement date.")
    clicked = b.button("Estimate a price", type="primary", width="stretch", key="go")

details = FlatDetails(town, flat_type, flat_model, float(area), *ES.parse_storey_range(storey),
                      int(lease_start), pd.Timestamp(year=sale_year, month=month, day=1))
if clicked or SS.pop("_quick_choice", False) or "result" not in SS:
    try:
        with threadpool_limits(1):  # the price is quick; its steps follow at the end of the page
            found = ES.estimate(model, None, details, shared_data.price_index(), meta,
                                opts, misses)
        SS["result"] = {"details": details, "estimate": found, "error": None}
    except ValueError as exc:
        SS["result"] = {"details": details, "estimate": None, "error": str(exc)}

# ================================================================ result

result = SS["result"]
waiting = result["details"] != details
RIGHT = right.container(key="est_right")
if result["error"]:
    RIGHT.error(f"Please check the details: {result['error']}")
    notices.stop_page()
est: ES.Estimate = result["estimate"]
flat: FlatDetails = result["details"]  # what was estimated, even if the form has changed since
flat_storey = f"{flat.storey_lower:02d} TO {flat.storey_upper:02d}"
similar = ES.comparable_sales(shared_data.summary(summaries.RECENT), flat)
closest = similar.head(ES.CLOSEST)

with RIGHT:
    note = ("<b>Press Estimate a price to use your new choices</b>" if waiting else
            f"The range covers {misses['coverage'] * 100:.0f}% of our misses in the 2025 check")
    st.html(
        '<div class="res"><div class="l">Estimated resale price</div>'
        f'<div class="p" data-testid="estimate-value">{money(est.price)}</div><div class="r">'
        f"<b>Likely between {money(est.range_low)} and {money(est.range_high)}</b><span>"
        f"{name(flat.flat_type)} flat in {name(flat.town)}, sold in {flat.sale_month:%B %Y}. "
        f"{note}</span></div></div>")
    if est.warnings:
        st.html("".join(f'<p class="warn">{w}</p>' for w in est.warnings))
    if len(similar):
        with st.container(key="skybox"):
            st_echarts(charts.sales_block(similar, len(closest), est.price, est.range_low,
                                          est.range_high),
                       height="clamp(112px, calc(60svh - 274px), 420px)", key="sales_block")
        st.html(
            '<div class="leg"><span><i style="background: var(--lit)"></i>The '
            f'{len(closest)} closest sales</span><span><i style="background: var(--mid)"></i>In '
            'the likely range</span><span><i style="background: var(--dim)"></i>Other sales'
            f"</span><span>Each window is one of {len(similar)} real sales in {name(flat.town)}, "
            "last 12 months</span></div>")
    else:
        st.html('<p class="warn">No similar flats were sold in the last 12 months of our data.</p>')
    middle = closest["resale_price"].median() if len(closest) >= 5 else None
    gap = (est.price / middle - 1) * 100 if middle else 0
    st.html(
        f'<div class="fx num"><div><b>{money(est.price / flat.floor_area_sqm)}</b><span>per square '
        f"metre</span></div><div><b>About {est.remaining_lease:.0f} years</b><span>left on the "
        "lease</span></div>" + (
            f'<div><b>{abs(gap):.1f}% {"above" if gap > 0 else "below"}</b><span>the closest '
            "sales (median)</span></div>" if middle else "") + "</div>")

# ================================================================ bar that stays in view


def quick_choice() -> None:
    SS["town"], SS["flat_type"], SS["storey"] = SS["q_town"], SS["q_type"], SS["q_storey"]
    SS["_quick_choice"] = True


SS["q_town"], SS["q_type"], SS["q_storey"] = flat.town, flat.flat_type, flat_storey
with st.container(key="bar"):
    a, b = st.columns([1, 1.55])
    ui.links(a, [("steps", "How we got there"), ("trust", "How far to trust it"),
                 ("sales", "Similar sales")])
    with b.container(key="quick"):
        price, a, b, c = st.columns([1.15, 1, 0.8, 0.95], vertical_alignment="center")
        price.html(f'<div class="pin num"><b>{money(est.price)}</b><span>Estimated resale price'
                   "</span></div>")
        a.selectbox("Change town", opts.towns, format_func=name, key="q_town",
                    on_change=quick_choice, label_visibility="collapsed")
        b.selectbox("Change flat type", opts.flat_types, format_func=name, key="q_type",
                    on_change=quick_choice, label_visibility="collapsed")
        c.selectbox("Change floor level", opts.storey_ranges, format_func=floors, key="q_storey",
                    on_change=quick_choice, label_visibility="collapsed")

# ================================================================ how we got there


def staircase(steps: pd.DataFrame) -> str:
    """From the average estimate to this flat, one detail at a time."""
    values = {
        "time_index": f"{flat.sale_month:%b %Y}", "town": name(flat.town),
        "flat_model": name(flat.flat_model), "lease_commence_year": f"{flat.lease_commence_year}",
        "storey_mid": floors(flat_storey), "rpi_lag1": "Before the sale",
        "flat_type": name(flat.flat_type), "floor_area_sqm": f"{flat.floor_area_sqm:.0f} m²"}
    path = [est.base_price, *(est.base_price + steps["dollar_effect"].cumsum())]
    spread = max(path) - min(path)
    bottom, top = min(path) - spread * 0.28, max(path) + spread * 0.14

    def place(v: float) -> float:
        return (v - bottom) / (top - bottom)

    def step(i: int, kind: str, label: str, sub: str, start: float, end: float, text: str) -> str:
        low, high = min(start, end), max(start, end)
        return (f'<div class="st1 {kind}" style="--i: {i}; --a: {place(low):.4f}; '
                f"--h: {(high - low) / (top - bottom):.4f}; --t: {place(high):.4f}; "
                f'--e: {place(end):.4f}"><div class="plot"><div class="v">{text}</div>'
                f'<div class="b"></div><div class="c"></div></div><div class="n">{label}'
                f"<span>{sub}</span></div></div>")

    cells = [step(0, "first", "Average estimate", "100 past sales", bottom, est.base_price,
                  money(est.base_price))]
    for i, r in enumerate(steps.itertuples()):
        up = r.dollar_effect > 0
        cells.append(step(i + 1, "up" if up else "down", r.label, values.get(r.feature, ""),
                          path[i], path[i + 1],
                          ("+" if up else "−") + money(abs(r.dollar_effect))))
    cells.append(step(len(steps) + 1, "tot", "This flat", "Our estimate", bottom, est.price,
                      money(est.price)))
    return f'<div class="stair num" style="--n: {len(cells)}">{"".join(cells)}</div>'


FULL = ui.full()
with FULL, ui.pair("a", [2.1, 1]) as (left, right):
    with ui.cell("steps", left):
        steps_place = st.empty()
    with ui.cell("trust", right):
        windows = "".join(f'<i class="{"a" if i < 50 else "m" if i < 89 else ""}"></i>'
                          for i in range(100))
        st.html(
            '<h2 id="trust">How far to trust it</h2><p class="sub">Picture 100 flats sold in '
            "January to November 2026 that our estimator had never seen</p>"
            f'<div class="trust"><div class="wins">{windows}</div><div class="wk num"><div><b>50'
            '</b><span><i style="background: var(--accent)"></i>within 3.6% of the real price'
            '</span></div><div><b>39</b><span><i style="background: var(--below)"></i>within 3.6% '
            'to 10%</span></div><div><b>11</b><span><i style="background: var(--sky)"></i>more '
            'than 10% away</span></div></div><div class="lim"><div><b>What it cannot see</b><p>The '
            "exact address, condition, renovation, view, direction it faces and what is nearby."
            "</p></div><div><b>Harder to estimate</b><p>Flats with a lease that began after "
            f"{opts.max_lease_in_training}, rare flat types, and times when prices move fast. One "
            "flat can still be off by more than 20%.</p></div><div><b>Not a valuation</b><p>HDB’s "
            "valuation process is separate. Estimates are not guaranteed prices.</p></div></div>"
            "</div>")
        with st.expander("What the estimate uses"):
            ui.explain("Town, flat type, flat design, size, floor level, the year the lease began, "
                       "the sale date and HDB's official price index from before the sale. "
                       f"{est.model_input.notes[0]} It learned from resale flats sold in "
                       f"2017–2025. Sales data up to {opts.latest_month:%B %Y}.")

# ================================================================ similar sales


def sale_rows(sales: pd.DataFrame, first: int = 7) -> str:
    """Each similar sale with its distance from the estimate."""
    low = min(sales["resale_price"].min(), est.price) * 0.985
    high = max(sales["resale_price"].max(), est.price) * 1.015

    def place(v: float) -> float:
        return (v - low) / (high - low)

    this = place(est.price)
    html = ('<div class="sr h"><span>Month</span><span>Address</span><span>Floors</span>'
            '<span class="q">Size</span><span class="q">Lease began</span>'
            f'<div class="ax" style="--z: {this:.4f}"><b>This flat, {money(est.price)}</b></div>'
            "<span>Price</span></div>")
    for i, r in enumerate(sales.itertuples()):
        if i == first:
            html += f"<details><summary>Show all {len(sales)} sales</summary>"
        at = place(r.resale_price)
        html += (
            f'<div class="sr"><span>{r.month:%b %Y}</span><span>{r.block} {name(r.street_name)}'
            f'</span><span>{"{}–{}".format(*ES.parse_storey_range(r.storey_range))}</span>'
            f'<span class="q">{r.floor_area_sqm:.0f} m²</span><span class="q">'
            f'{int(r.lease_commence_year)}</span><div class="ax" style="--z: {this:.4f}; '
            f"--p: {at:.4f}; --l: {min(at, this):.4f}; --w: {abs(at - this):.4f}\"><i></i><u></u>"
            f"</div><span>{money(r.resale_price)}</span></div>")
    return html + ("</details>" if len(sales) > first else "")


if len(closest):
    with FULL, ui.cell("sales"):
        below = int((closest["resale_price"] <= est.price).sum())
        st.html(f'<h2 id="sales">What similar flats in {name(flat.town)} sold for</h2>'
                f'<p class="sub">The {len(closest)} closest sales had a median price of '
                f"{money(closest['resale_price'].median())}. {below} of them sold at or below this "
                "estimate</p>")
        st.html(f'<div class="sales num">{sale_rows(closest)}</div>')
        older = ("Your sale date is earlier than these sales, so part of any difference comes from "
                 "prices changing over time. " if flat.sale_month
                 < opts.latest_month - pd.DateOffset(months=11) else "")
        st.html('<p class="small">Closest by size, design, lease, floor level and date, within 10 '
                f"square metres. Median price: {words.MEDIAN}. {older}These sales are not used to "
                "make the estimate.</p>")


# ================================================================ the steps, worked out last


def draw_steps() -> None:
    steps = words.label_steps(est.steps)
    big = steps.loc[steps["dollar_effect"].abs().idxmax()]
    st.html(f'<h2 id="steps">How we got there, step by step</h2><p class="sub">{big["label"]} '
            f'made the biggest difference: about {money(abs(big["dollar_effect"]))} '
            f'{"up" if big["dollar_effect"] > 0 else "down"}</p>')
    st.html(staircase(steps))
    st.html('<p class="small">We start from the average estimate for 100 flats sold in '
            "2017–2025. Green moves the price up and red moves it down. The steps add up "
            "exactly to the estimate. The scale starts above $0 so the small steps can be "
            "seen. They show how our estimator works, not what is certain to change a real "
            "price.</p>")
    with st.expander("The biggest steps in words"):
        up, down = ES.factor_sentences(steps, flat)
        a, b = st.columns(2)
        for col, title, kind, mark, lines in (
                (a, "Pushed the estimate up", "factor-up", "▲", up),
                (b, "Pushed the estimate down", "factor-down", "▼", down)):
            col.markdown(f"**{title}**" + ("".join(
                f"<div class='{kind}'>{mark} {s}</div>" for s in lines) or ": nothing"
            ).replace("$", "\\$"), unsafe_allow_html=True)


if est.steps is None:  # the page is ready to use; this part takes a few seconds
    with steps_place.container():
        st.html('<h2 id="steps">How we got there, step by step</h2>'
                '<p class="sub">Working out the steps…</p>')
    est.base_price, est.steps = price_steps(flat)
with steps_place.container(key="stepsbox"):
    draw_steps()
