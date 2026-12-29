"""Front page: the estate picture with the title, then one screen of cards with real numbers.

Reads only small summary files and a simplified map, never the full sales table. The price model
is loaded last, for the estimate card.
"""

from __future__ import annotations

import charts
import pandas as pd
import shared_data
import streamlit as st
import theme
from page_ui import money
from streamlit_echarts import Map, st_echarts
from threadpoolctl import threadpool_limits

from hdb import estimator as ES
from hdb import summaries, town_map
from hdb.estimator import display_name
from hdb.predict import FlatDetails

# Pictures are served from app/static. The page colours in .streamlit/config.toml equal the
# colour of the sky in each picture, so the picture has no visible edge.
_PICTURE = """<picture>
<source media="(max-width: 900px)" srcset="app/static/hero-{name}-phone.webp">
<img class="{name}" src="app/static/hero-{name}.webp" width="2304" height="1536" alt="{alt}"
{extra}></picture>"""
_ALT = "Blue ink drawing of an HDB estate with tall blocks, an MRT train and trees"


def _pictures() -> str:
    """Both pictures (for the soft crossfade), the one in view first."""
    def one(name: str, alt: str) -> str:
        first = "high" if theme.mode() == name else "low"
        return _PICTURE.format(name=name, alt=alt, extra=f'fetchpriority="{first}"')

    return f'<div class="scene">{one("light", _ALT)}{one("dark", "")}</div>'


# Heights of the charts: the cards of the second screen share the height of the window
_CARDS = "max(600px, calc(var(--vh) - 234px))"
_MAP = "clamp(240px, 20.3vw, 430px)"
_SPREAD = f"max(90px, calc({_CARDS} - 84px - {_MAP} - 184px))"
_HILL = f"max(190px, calc(({_CARDS} - 16px)*.61 - 124px))"
_SALES = f"max(130px, calc(({_CARDS} - 16px)*.58 - 210px))"
TYPICAL_FLOORS = (7, 9)


def ordinal(n: int) -> str:
    end = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{end}"


def _open(pages: dict, key: str, label: str, page: str) -> None:
    """The title of a card, which opens the card's page."""
    with st.container(key=f"o_{key}"):
        st.page_link(pages[page], label=label, width="stretch")


def _text(html: str) -> None:
    st.html(f'<div class="c">{html}</div>')


def _hero(pages: dict) -> None:
    with st.container(key="hero"):
        st.html(_pictures())
        with st.container(key="hero_text"):
            st.html('<h1 class="title"><span>SG HDB </span><span>Intelligence</span></h1>'
                    '<div class="say"><b>Know what a flat is really worth</b><p>See what HDB '
                    "flats sold for, and estimate a price from official sales data</p></div>")
            with st.container(key="hero_buttons", horizontal=True):
                for key in ("estimator", "affordability"):
                    with st.container(key=f"go_{key}", width="content"):
                        st.page_link(pages[key])
        st.html('<a class="down" href="#look">See the numbers</a>')


def _town_from_map(towns: list[str]) -> None:
    """A town pressed on the map becomes the chosen town."""
    event = (st.session_state.get("home_map") or {}).get("chart_event")
    town = event.get("value", event) if isinstance(event, dict) else event
    if town in towns and town != st.session_state.get("_map_town"):
        st.session_state["home_town"] = town
    st.session_state["_map_town"] = town


def _choose(sales: pd.DataFrame) -> tuple[str, str]:
    towns = sorted(sales["town"].unique())
    _town_from_map(towns)
    st.session_state.setdefault("home_town", "TAMPINES")
    with st.container(key="pick"):
        title, a, b = st.columns([2.2, 0.7, 0.7])
        heading = title.empty()
        town = a.selectbox("Town", towns, format_func=display_name, key="home_town",
                           label_visibility="collapsed")
        sold = set(sales.loc[sales["town"] == town, "flat_type"])
        types = [t for t in theme.FLAT_TYPE_ORDER if t in sold]
        if st.session_state.get("home_type") not in types:
            st.session_state["home_type"] = "4 ROOM" if "4 ROOM" in types else types[0]
        flat_type = b.selectbox("Flat type", types, format_func=display_name, key="home_type",
                                label_visibility="collapsed")
        heading.html(f'<h2 id="look">{display_name(flat_type)} flats in {display_name(town)}</h2>')
    return town, flat_type


def _budget_card(pages: dict, sales: pd.DataFrame, town: str, flat_type: str) -> None:
    _open(pages, "aff", "What can I afford?", "affordability")
    budget = st.slider("Your budget", 200_000, 1_500_000, 600_000, 2 * summaries.BAND_SIZE,
                       format="$%,d", key="home_budget")
    table = summaries.within_budget(sales, budget)
    mine = table[(table["town"] == town) & (table["flat_type"] == flat_type)].iloc[0]
    st.html(f'<div class="two"><div class="v" style="white-space: nowrap">'
            f'{(table["share_pct"] >= 50).sum()} of {len(table)}</div><div class="c">choices fit '
            f'<br>this budget</div></div><div class="bar2"><i style="transform: '
            f'scaleX({mine["share_pct"] / 100:.3f})"></i></div><div class="c">'
            f'<b>{mine["share_pct"]:.0f}%</b> of {display_name(flat_type)} flats in '
            f"{display_name(town)} sold for this or less</div>")


def _map_card(pages: dict, sales: pd.DataFrame, town: str, flat_type: str) -> None:
    _open(pages, "map", "Town prices", "explorer")
    prices = town_map.town_prices(sales, flat_type)
    mine = prices[prices["town"] == town]
    row, rank = mine.iloc[0], int(mine.index[0]) + 1
    st.html(f'<div class="two"><div class="v">{money(row["median_price"])}</div><div class="c">'
            f"median price <br><b>{ordinal(rank)} highest</b> of {len(prices)} towns</div></div>")
    st_echarts(charts.price_map(prices, town), map=Map("hdb_towns", shared_data.town_areas()),
               height=_MAP, key="home_map", on_change=lambda: None,
               events={"click": "function (p) { return p.data && p.data.town; }"})
    few = " (few: less reliable)" if row["low_sample"] else ""
    _text(f"<b>What they sold for</b>, {row['sales']:,} sales in the last 12 months{few}")
    st_echarts(charts.price_spread(town_map.price_counts(sales, town, flat_type),
                                   row["median_price"]), height=_SPREAD, key="home_spread")


def _month_card(end: pd.Timestamp) -> None:
    monthly = shared_data.summary(summaries.MONTHLY)
    now = monthly[(monthly["month"] == end) & (monthly["flat_type"] == summaries.ALL)].iloc[0]
    st.html(f'<div class="brief"><span>All flats, {end:%b %Y}</span><span><b>{now["sales"]:,}</b>'
            f'sold</span><span><b>{money(now["median_price"])}</b>median</span></div>')


def _trend_card(pages: dict, town: str, flat_type: str) -> None:
    _open(pages, "trend", "Price trend", "market")
    trend = shared_data.yearly_trend(town, flat_type)
    full = trend[trend["is_complete"]]
    last = (full if len(full) else trend).iloc[-1]
    before = trend.loc[trend["year"] == last["year"] - 1, "median_price"]
    change = ""
    if len(before):
        pct = (last["median_price"] / before.iloc[0] - 1) * 100
        change = f"<b>{pct:+.1f}%</b> compared with {last['year'] - 1}"
    st.html(f'<div class="two"><div class="v">{money(last["median_price"])}</div><div class="c">'
            f'median price in {last["period"]} <br>{change}</div></div>')
    with st.container(key="hillwrap"):
        st_echarts(charts.hill(trend, trend, small=True), height=_HILL, key="home_hill")


def _sales_card(pages: dict, recent: pd.DataFrame) -> None:
    _open(pages, "sales", "Recent sales", "estimator")
    latest = recent.sort_values("month", ascending=False, kind="stable").head(4)
    st.html("<div>" + "".join(
        f'<div class="rs"><span>{r.block} {display_name(r.street_name)}</span>'
        f"<span>{r.month:%b %Y}</span><b>{money(r.resale_price)}</b></div>"
        for r in latest.itertuples()) + "</div>")


@st.cache_data(show_spinner=False, max_entries=200, ttl=86_400)
def typical_estimate(town: str, flat_type: str, month: pd.Timestamp) -> dict:
    """Estimate for a flat of the usual size, design and age of its type."""
    model, meta, form, misses = shared_data.estimator_parts()
    designs = form.models_by_type[flat_type]
    flat = FlatDetails(
        town, flat_type, "MODEL A" if "MODEL A" in designs else designs[0],
        float(round(form.area_stats.loc[flat_type]["median"])), *TYPICAL_FLOORS,
        int(form.lease_median.get(flat_type, 1995)), month)
    with threadpool_limits(1):  # one flat needs one thread
        result = ES.estimate(model, None, flat, shared_data.price_index(), meta, form, misses)
    return {"flat": flat, "price": result.price, "low": result.range_low,
            "high": result.range_high}


def _estimate_card(pages: dict, recent: pd.DataFrame, town: str, flat_type: str) -> None:
    _open(pages, "est", "Estimate a price", "estimator")
    now = pd.Timestamp.today()
    e = typical_estimate(town, flat_type, pd.Timestamp(now.year, now.month, 1))
    flat = e["flat"]
    st.html(f'<div class="v">{money(e["price"])}</div><div class="c">Likely {money(e["low"])} to '
            f'{money(e["high"])} <br>{flat.floor_area_sqm:.0f} m², floors {flat.storey_lower}–'
            f"{flat.storey_upper}, lease from {flat.lease_commence_year}</div>")
    similar = ES.comparable_sales(recent, flat)
    if len(similar):
        st_echarts(charts.sales_block(similar, ES.CLOSEST, e["price"], e["low"], e["high"],
                                      small=True), height=_SALES, key="home_sales")
        _text("Each window is a real sale, last 12 months")


@st.fragment  # a new choice redraws the cards, not the whole page
def _cards(pages: dict) -> None:
    sales = shared_data.summary(summaries.AFFORDABILITY)
    with st.container(key="look"):
        town, flat_type = _choose(sales)
        recent = shared_data.summary(summaries.RECENT)
        mine = recent[(recent["town"] == town) & (recent["flat_type"] == flat_type)]
        with st.container(key="cards"):
            left, middle, right = st.columns([1.05, 1.12, 1.3])
            first = left.container()
            estimate = first.container(key="c_est")
            with first.container(key="c_aff"):
                _budget_card(pages, sales, town, flat_type)
            with middle.container(key="c_map"):
                _map_card(pages, sales, town, flat_type)
            with middle.container(key="c_brief"):
                _month_card(shared_data.latest_summary_month())
            with right.container(key="c_trend"):
                _trend_card(pages, town, flat_type)
            with right.container(key="c_sales"):
                _sales_card(pages, mine)
            with estimate:  # last, because the price model takes longest to load
                _estimate_card(pages, recent, town, flat_type)


def render(pages: dict) -> None:
    theme.page("home")
    _hero(pages)
    _cards(pages)
