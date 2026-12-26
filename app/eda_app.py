"""Market dashboard: interactive exploration of HDB resale data (built in Milestone 3).

Run from the project root:
    streamlit run app/eda_app.py

Market dashboard page of the public app (also runnable on its own).
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shared_data
import streamlit as st

from hdb import config, eda

st.set_page_config(page_title="HDB Intelligence · Market dashboard", page_icon="🏢", layout="wide")

TEAL = "#0f766e"
AMBER = "#b45309"
SLATE = "#64748b"
RED = "#dc2626"
FLAT_TYPE_ORDER = ["1 ROOM", "2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE",
                   "MULTI-GENERATION"]
FLAT_COLORS = dict(zip(FLAT_TYPE_ORDER, ["#cbd5e1", "#94a3b8", "#5eead4", "#0f766e",
                                         "#134e4a", "#b45309", "#78350f"], strict=True))
MAIN_TYPES = ["3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE"]
SGD = {"tickprefix": "$", "tickformat": ",.0f"}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1320px;}
    h1 {font-size: 1.9rem !important; font-weight: 700 !important; margin-bottom: 0 !important;}
    h3 {font-size: 1.15rem !important; font-weight: 650 !important; margin-top: 1.4rem !important;
        margin-bottom: 0.2rem !important;}
    .subtitle {color: #475569; font-size: 0.95rem; margin: 0.2rem 0 0.9rem 0;}
    .badge {display: inline-block; background: #ccfbf1; color: #115e59; font-size: 0.72rem;
            font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: 8px;
            vertical-align: middle; letter-spacing: 0.03em;}
    .kpi {background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
          padding: 14px 16px; height: 100%;}
    .kpi .label {font-size: 0.74rem; color: #64748b; text-transform: uppercase;
                 letter-spacing: 0.05em; font-weight: 600;}
    .kpi .value {font-size: 1.5rem; font-weight: 700; color: #0f172a; margin-top: 4px;
                 white-space: nowrap;}
    .kpi .sub {font-size: 0.8rem; color: #64748b; margin-top: 2px;}
    .explain {color: #475569; font-size: 0.86rem; line-height: 1.45; margin: -0.4rem 0 0.6rem 0;}
    .explain b {color: #1f2937;}
    .insight {background: #f0fdfa; border-left: 4px solid #0f766e; padding: 10px 14px;
              border-radius: 6px; margin: 6px 0 14px 0; font-size: 0.9rem; line-height: 1.5;}
    .caution {background: #fffbeb; border-left: 4px solid #b45309; padding: 10px 14px;
              border-radius: 6px; margin: 6px 0 14px 0; font-size: 0.9rem; line-height: 1.5;}
    .chips {margin: 0 0 0.6rem 0;}
    .chip {display: inline-block; background: #fff7ed; color: #9a3412; border: 1px solid #fed7aa;
           font-size: 0.78rem; padding: 3px 10px; border-radius: 999px; margin: 0 6px 6px 0;}
    [data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e2e8f0;}
    .stTabs [data-baseweb="tab-list"] {gap: 2px; border-bottom: 1px solid #e2e8f0;}
    .stTabs [data-baseweb="tab"] {padding: 10px 18px; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data (cached)

@st.cache_resource(show_spinner="Loading resale data…")
def load() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Shared read-only data (one copy for all visitors; see shared_data.py).
    The partial month is removed once here; every chart excludes it anyway."""
    df = shared_data.resale_complete_months()
    rpi = shared_data.price_index()
    geo = shared_data.planning_areas()
    quality = json.loads((config.REPORTS_DIR / "data_quality.json").read_text("utf-8"))
    return df, rpi, geo, quality


def filtered(years: tuple[int, int], towns: tuple[str, ...], flat_types: tuple[str, ...]
             ) -> pd.DataFrame:
    return shared_data.resale_filtered(years, towns, flat_types)  # shared, read-only


@st.cache_data(show_spinner=False, max_entries=20)
def quarterly_vs_index_cached(start_year: int) -> pd.DataFrame:
    df, rpi, *_ = load()
    return eda.quarterly_vs_index(df, rpi, start_year=start_year)


# ---------------------------------------------------------------- UI helpers

def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)


def note(text: str, kind: str = "insight") -> None:
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def explain(text: str) -> None:
    """Plain-English explanation shown directly under a chart."""
    st.markdown(f'<div class="explain">{text}</div>', unsafe_allow_html=True)


def chips(items: list[str]) -> None:
    if items:
        st.markdown('<div class="chips">' + "".join(f'<span class="chip">⚠ {i}</span>'
                                                    for i in items) + "</div>",
                    unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 420, legend: bool = True,
          title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=10, r=10, t=50 if title else 30, b=10),
        title=dict(text=title, x=0, font=dict(size=14, color="#334155")) if title else None,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12.5, color="#1f2937"),
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="")
        if legend else None,
        showlegend=legend,
    )
    fig.update_xaxes(title_font=dict(size=12, color=SLATE))
    fig.update_yaxes(title_font=dict(size=12, color=SLATE), gridcolor="#eef2f7")
    return fig


def show(fig: go.Figure, height: int = 420, legend: bool = True, title: str | None = None
         ) -> None:
    st.plotly_chart(style(fig, height, legend, title), width="stretch",
                    config={"displaylogo": False})


def money(v: float) -> str:
    return f"${v:,.0f}"


def year_picker(full: pd.DataFrame, label: str, key: str) -> int:
    """Pick one year for snapshot comparisons; defaults to the latest complete year."""
    years = sorted(int(y) for y in full["year"].unique())
    complete = set(eda.complete_years(full))
    default = max(complete) if complete else years[-1]
    return st.selectbox(label, years, index=years.index(default), key=key,
                        format_func=lambda y: f"{y}" if y in complete else f"{y} (incomplete)")


def period_warnings(yr_from: int, yr_to: int) -> list[str]:
    """Limitations that apply to the selected years."""
    w = []
    if yr_from < 2012 <= yr_to:
        w.append("Mar 2012: month definition changes (approval → registration date)")
    if yr_to >= 2026:
        w.append("Dec 2026 incomplete: excluded from trends")
    if yr_from <= 2014 and yr_to >= 2012:
        w.append("2012–2014: storey bands are 5 floors wide")
    if yr_to - yr_from >= 5:
        w.append("Prices are nominal (not inflation-adjusted)")
    return w


# ---------------------------------------------------------------- sidebar

df_all, rpi, geo, quality = load()
all_towns = sorted(map(str, df_all["town"].unique()))
MIN_YEAR, MAX_YEAR = int(df_all["year"].min()), int(df_all["year"].max())
DEFAULTS = {"f_years": (MIN_YEAR, MAX_YEAR), "f_types": [], "f_towns": []}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_filters() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar:
    st.markdown("### 🏢 HDB Intelligence")
    st.caption("Market dashboard · exploratory analysis")
    years = st.slider("Years", MIN_YEAR, MAX_YEAR, key="f_years")
    flat_types = st.multiselect("Flat types", FLAT_TYPE_ORDER, key="f_types",
                                placeholder="All flat types")
    towns = st.multiselect("Towns", all_towns, key="f_towns", placeholder="All towns")
    st.button("Reset filters", on_click=reset_filters, width="stretch")
    st.divider()
    cov = quality["coverage"]
    st.caption(f"**Data:** {cov['first_month']} to {cov['last_month']} · "
               f"{quality['rows']:,} transactions · HDB via data.gov.sg")
    st.caption("**Prices:** nominal SGD. Medians throughout (a few very expensive flats "
               "distort averages).")
    st.caption("See **Method & limitations** for what this data cannot tell you.")

data = filtered(tuple(years), tuple(towns), tuple(flat_types))
full = eda.complete_months(data)

st.markdown('<h1>Singapore HDB Resale Market <span class="badge">1990–2026</span></h1>',
            unsafe_allow_html=True)
st.markdown('<div class="subtitle">Official HDB resale transactions, 1990–2026. '
            "Filters on the left apply to every tab unless a chart says otherwise.</div>",
            unsafe_allow_html=True)
chips(period_warnings(*years))

if full.empty:
    st.warning("No transactions match these filters. Widen the year range or press "
               "**Reset filters**.")
    st.stop()

tab_overview, tab_towns, tab_types, tab_drivers, tab_quality, tab_about = st.tabs(
    ["Overview", "Towns", "Flat types", "Price drivers", "Data quality",
     "Method & limitations"])

# ================================================================ OVERVIEW

with tab_overview:
    yearly = eda.add_yoy(eda.price_trend(data, "Y"))
    complete_y = yearly[yearly["is_complete"]]
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Transactions", f"{len(full):,}",
        f"{full['month'].min():%b %Y} – {full['month'].max():%b %Y} (complete months)")
    if not complete_y.empty:
        last = complete_y.iloc[-1]
        chg = last["median_price_change_pct"]
        kpi(c2, f"Median price · {last['period']}", money(last["median_price"]),
            f"{chg:+.1f}% vs previous year" if pd.notna(chg) else "latest complete year")
        kpi(c3, f"Median per sqm · {last['period']}", money(last["median_psm"]),
            "price ÷ floor area")
    else:
        kpi(c2, "Median price", "—", "no complete year in selection")
        kpi(c3, "Median per sqm", "—", "no complete year in selection")
    kpi(c4, "Towns · flat types", f"{full['town'].nunique()} · {full['flat_type'].nunique()}",
        "in current selection")

    st.markdown("### Price trend")
    k1, k2, k3 = st.columns([1.2, 1.6, 1])
    freq_label = k1.segmented_control("Period", ["Yearly", "Quarterly", "Monthly"],
                                      default="Yearly", key="ov_freq") or "Yearly"
    metric = k2.segmented_control("Measure", ["Median price", "Median price per sqm"],
                                  default="Median price", key="ov_metric") or "Median price"
    split = k3.toggle("Split by flat type", key="ov_split")
    freq = {"Yearly": "Y", "Quarterly": "Q", "Monthly": "M"}[freq_label]
    col = "median_price" if metric == "Median price" else "median_psm"
    trend = eda.price_trend(data, freq, by="flat_type" if split else None)
    if split:
        trend = trend[trend["flat_type"].isin(MAIN_TYPES)]
        fig = px.line(trend, x="period_start", y=col, color="flat_type",
                      color_discrete_map=FLAT_COLORS,
                      labels={"period_start": "", col: f"{metric} (SGD)"})
    else:
        fig = px.line(trend, x="period_start", y=col, color_discrete_sequence=[TEAL],
                      labels={"period_start": "", col: f"{metric} (SGD)"})
        fig.update_traces(name=metric, showlegend=True)
        inc = trend[~trend["is_complete"]]
        if not inc.empty:
            fig.add_scatter(x=inc["period_start"], y=inc[col], mode="markers",
                            marker=dict(color=RED, size=9), name="Incomplete period")
    if years[0] < 2012 <= years[1]:
        fig.add_vline(x=eda.DATE_BASIS_CHANGE, line_dash="dash", line_color=SLATE)
        fig.add_annotation(x=eda.DATE_BASIS_CHANGE, y=1, yref="paper", showarrow=False,
                           text=" Mar 2012: date definition changes", xanchor="left",
                           font=dict(size=11, color=SLATE))
    fig.update_yaxes(**SGD)
    show(fig, 440)
    explain("<b>What this shows:</b> the typical (median) resale price in each period. "
            "Red dots mark periods with missing months, e.g. 2026 without December. "
            "<b>Price per sqm</b> removes the effect of flat size and is better for comparing "
            "periods when the mix of flats changes.")
    note("<b>Across all data:</b> prices rose sharply to a 1997 peak, fell about 26% by "
         "2002, doubled between 2006 and 2013, eased about 12% to 2019, then rose about 57% "
         "to 2025. Since mid-2025 price per sqm has levelled off.")

    st.markdown("### Our median vs HDB's official Resale Price Index")
    q = quarterly_vs_index_cached(max(2009, min(years[0], 2024)))
    fig = go.Figure()
    fig.add_scatter(x=q["period_start"], y=q["psm_rebased"], name="Median price per sqm "
                    "(this data)", line=dict(color=TEAL, width=2.5))
    fig.add_scatter(x=q["period_start"], y=q["rpi_rebased"], name="Official Resale Price Index",
                    line=dict(color=AMBER, width=2.5, dash="dash"))
    fig.update_yaxes(title="Index (first quarter shown = 100)")
    show(fig, 360)
    explain("<b>What this shows:</b> both lines start at 100, so you compare their shape, not "
            "their level. <b>Uses all towns and flat types</b> (ignores filters) because the "
            "official index covers the whole market. The two lines are not identical measures: "
            "HDB's index adjusts for the mix of flats sold; a plain median does not. That "
            "explains the gap in 2014–2020. The close match overall is a check that the "
            "cleaned data is sound.")

    st.markdown("### Transactions per year")
    vol = eda.price_trend(data, "Y")
    vol["status"] = vol["is_complete"].map({True: "Full year", False: "Incomplete year"})
    fig = px.bar(vol, x="period_start", y="transactions", color="status",
                 color_discrete_map={"Full year": TEAL, "Incomplete year": "#fca5a5"},
                 labels={"period_start": "", "transactions": "Transactions"})
    show(fig, 300)
    explain("<b>What this shows:</b> how many resales were recorded each year. Volume before "
            "and after March 2012 is not directly comparable: the month definition changed, "
            "and monthly volume jumped about 32% at that point.")

# ================================================================ TOWNS

with tab_towns:
    st.markdown("### Town comparison")
    t1, t2, t3 = st.columns([1, 1.3, 1.2])
    with t1:
        sel_year = year_picker(full, "Year", "town_year")
    with t2:
        type_opts = ["All flat types"] + [t for t in FLAT_TYPE_ORDER
                                          if t in full["flat_type"].astype(str).unique()]
        cmp_type = st.selectbox("Compare within", type_opts, key="town_type",
                                help="Comparing one flat type is fairer: towns differ in "
                                     "which flats they sell.")
    with t3:
        measure = st.segmented_control("Measure", ["Price per sqm", "Price"],
                                       default="Price per sqm", key="town_measure") \
            or "Price per sqm"
    snap = eda.filter_data(data, years=(sel_year, sel_year),
                           flat_types=None if cmp_type == "All flat types" else [cmp_type])
    if eda.complete_months(snap).empty:
        st.info("No sales for this combination. Choose another year or flat type.")
    else:
        ty = eda.group_summary(snap, "town")
        mcol = "median_psm" if measure == "Price per sqm" else "median_price"
        mlabel = f"Median {measure.lower()} (SGD)"
        if measure == "Price" and cmp_type == "All flat types":
            chips(["Median price across all flat types mixes small and large flats. "
                   "Use price per sqm or pick one flat type for a fairer comparison."])
        m_left, m_right = st.columns([1.1, 1])
        with m_left:
            areas = eda.planning_area_values(ty, mcol)
            fig = px.choropleth_map(
                areas, geojson=geo, locations="planning_area",
                featureidkey="properties.PLN_AREA_N", color=mcol, hover_name="town",
                hover_data={"planning_area": True, mcol: ":$,.0f", "transactions": ":,"},
                color_continuous_scale="Tealgrn", map_style="carto-positron",
                center={"lat": 1.355, "lon": 103.82}, zoom=9.5, opacity=0.8,
                labels={mcol: mlabel, "planning_area": "Planning area",
                        "transactions": "Sales"})
            fig.update_layout(coloraxis_colorbar=dict(orientation="h", y=-0.02, yanchor="top",
                                                      thickness=10, len=0.9, title=""))
            show(fig, 500, legend=False, title=f"{mlabel}, {sel_year} · {cmp_type.lower()}")
            explain("Darker = more expensive. Grey areas have no HDB resale sales in the "
                    "selection. Kallang/Whampoa and Central Area span several planning areas "
                    "and are shaded on each (approximate). Map tiles need internet.")
        with m_right:
            bar = ty.sort_values(mcol)
            bar["sample"] = bar["low_sample"].map({True: "Fewer than 30 sales",
                                                   False: "30+ sales"})
            fig = px.bar(bar, x=mcol, y="town", orientation="h", color="sample",
                         color_discrete_map={"30+ sales": TEAL, "Fewer than 30 sales": "#99f6e4"},
                         hover_data={"transactions": ":,", "median_floor_area": ":.0f",
                                     "median_remaining_lease": ":.0f", "sample": False},
                         labels={mcol: mlabel, "town": "", "transactions": "Sales",
                                 "median_floor_area": "Median sqm",
                                 "median_remaining_lease": "Median lease left (yrs)"})
            fig.update_xaxes(**SGD)
            fig.update_yaxes(categoryorder="array",
                             categoryarray=bar["town"].astype(str).tolist())
            show(fig, 540)
            explain("Light bars have fewer than 30 sales, so their median is less reliable. "
                    "Hover a bar to see median flat size and remaining lease: towns also "
                    "differ in these, which affects price.")
        top, bottom = ty.iloc[0], ty.iloc[-1]
        note(f"<b>{sel_year}, {cmp_type.lower()}:</b> highest {measure.lower()} is "
             f"{str(top['town']).title()} ({money(top[mcol])}), lowest is "
             f"{str(bottom['town']).title()} ({money(bottom[mcol])}). Town differences are "
             "<b>associations</b>: towns also differ in flat age, lease, size and amenities, "
             "so location is not the only explanation.")

    st.markdown("### Towns over time")
    town_list = sorted(full["town"].astype(str).unique())
    default_towns = [t for t in ["QUEENSTOWN", "TAMPINES", "WOODLANDS", "PUNGGOL"]
                     if t in town_list] or town_list[:3]
    pick = st.multiselect("Towns to compare (up to 8)", town_list, default=default_towns,
                          max_selections=8, key="town_pick")
    if pick:
        tt = eda.price_trend(eda.filter_data(data, towns=pick), "Y", by="town")
        tt = tt[tt["is_complete"]]
        fig = px.line(tt, x="period_start", y="median_psm", color="town", markers=True,
                      labels={"period_start": "", "median_psm": "Median price per sqm (SGD)"})
        fig.update_yaxes(**SGD)
        show(fig, 400)
        explain("Median price per sqm per complete year for the selected towns. Newer towns "
                "(e.g. Punggol) only appear once they had resale flats.")

    st.markdown("### Growth between two years")
    full_years = eda.complete_years(full)
    if len(full_years) >= 2:
        g1, g2, _ = st.columns([1, 1, 2])
        start = g1.selectbox("From", full_years, key="g_from",
                             index=full_years.index(2017) if 2017 in full_years else 0)
        end = g2.selectbox("To", full_years, key="g_to", index=len(full_years) - 1)
        if start < end:
            growth = eda.town_growth(data, start, end).sort_values("change_pct")
            fig = px.bar(growth, x="change_pct", y="town", orientation="h",
                         color_discrete_sequence=[AMBER],
                         labels={"change_pct": f"Change in median price per sqm, "
                                               f"{start}→{end}", "town": ""})
            fig.update_xaxes(ticksuffix="%")
            show(fig, 560, legend=False)
            explain("Percentage change in each town's median price per sqm between the two "
                    "years (complete years only).")
            note("<b>Not a pure price change.</b> Growth mixes real price movement with "
                 "changes in <b>which</b> flats were sold. Towns where many newer flats became "
                 "eligible for resale (e.g. Sembawang, Sengkang) show faster growth partly "
                 "because newer flats sell for more per sqm.", "caution")
        else:
            st.info("Choose a 'From' year earlier than the 'To' year.")
    else:
        st.info("Select at least two complete years to compare growth.")

# ================================================================ FLAT TYPES

with tab_types:
    st.markdown("### Prices by flat type")
    with st.columns([1, 3])[0]:
        ft_year = year_picker(full, "Year", "ft_year")
    snap = eda.complete_months(eda.filter_data(data, years=(ft_year, ft_year)))
    a, b = st.columns(2)
    with a:
        fig = px.box(snap, x="flat_type", y="resale_price", color="flat_type",
                     category_orders={"flat_type": FLAT_TYPE_ORDER},
                     color_discrete_map=FLAT_COLORS, points=False,
                     labels={"flat_type": "", "resale_price": "Resale price (SGD)"})
        fig.update_yaxes(**SGD)
        show(fig, 420, legend=False, title=f"Resale price, {ft_year}")
    with b:
        fig = px.box(snap, x="flat_type", y="price_per_sqm", color="flat_type",
                     category_orders={"flat_type": FLAT_TYPE_ORDER},
                     color_discrete_map=FLAT_COLORS, points=False,
                     labels={"flat_type": "", "price_per_sqm": "Price per sqm (SGD)"})
        fig.update_yaxes(**SGD)
        show(fig, 420, legend=False, title=f"Price per sqm, {ft_year}")
    explain("<b>How to read a box:</b> the line in the middle is the median; the box holds the "
            "middle 50% of sales; the whiskers show the usual range. One year only, so prices "
            "from different years are not mixed. Bigger flats cost more in total but "
            "slightly <b>less per sqm</b>.")

    summ = eda.group_summary(snap, "flat_type")
    summ["flat_type"] = pd.Categorical(summ["flat_type"], FLAT_TYPE_ORDER, ordered=True)
    st.dataframe(
        summ.sort_values("flat_type").drop(columns="low_sample"), hide_index=True,
        width="stretch",
        column_config={
            "flat_type": "Flat type",
            "transactions": st.column_config.NumberColumn("Sales", format="%d"),
            "median_price": st.column_config.NumberColumn("Median price", format="$%,.0f"),
            "p25_price": st.column_config.NumberColumn("25th percentile", format="$%,.0f"),
            "p75_price": st.column_config.NumberColumn("75th percentile", format="$%,.0f"),
            "median_psm": st.column_config.NumberColumn("Median $/sqm", format="$%,.0f"),
            "median_floor_area": st.column_config.NumberColumn("Median sqm", format="%.0f"),
            "median_remaining_lease": st.column_config.NumberColumn("Median lease left (yrs)",
                                                                    format="%.1f"),
        })
    explain(f"Summary for {ft_year}. Flat types with very few sales (e.g. 1-room, "
            "multi-generation) have unreliable medians.")

    st.markdown("### Share of sales by flat type")
    mix = eda.flat_type_mix(data).reset_index().melt(id_vars="year", var_name="flat_type",
                                                    value_name="share")
    fig = px.area(mix, x="year", y="share", color="flat_type",
                  category_orders={"flat_type": FLAT_TYPE_ORDER},
                  color_discrete_map=FLAT_COLORS,
                  labels={"share": "Share of transactions", "year": ""})
    fig.update_yaxes(tickformat=".0%")
    show(fig, 400)
    explain("Each year adds up to 100%. Shows which flat types were sold, not prices.")
    note("<b>Across all data:</b> 3-room flats were 56% of resales in 1990 and 25% in 2025; "
         "4-room flats rose from 24% to 43%. When more large flats are sold, the overall "
         "median price rises even if no individual flat type got more expensive. This is a "
         "<b>mix effect</b>: compare within one flat type or use price per sqm.", "caution")

# ================================================================ PRICE DRIVERS

with tab_drivers:
    modern = eda.filter_data(data, years=(max(eda.MODEL_ERA_START, years[0]), years[1]))
    if eda.complete_months(modern).empty:
        st.info("Price drivers use 2017 onwards (consistent storey bands and official "
                "remaining lease). Include 2017 or later in the year filter.")
    else:
        note("<b>How to read 'like-for-like %':</b> each flat's price per sqm is compared with "
             "the median of flats in the <b>same town, flat type and year</b>. +10% means "
             "10% more per sqm than similar flats. This removes the biggest confounders "
             "(location, flat size class, market timing), but not all of them. "
             "Uses 2017 onwards; town and flat type filters apply.")
        a, b = st.columns(2)
        with a:
            sp = eda.premium_by(modern, "storey_range")
            sp = sp[~sp["low_sample"]].assign(
                storey=lambda d: d["storey_range"].astype(str).map(eda.storey_label))
            fig = px.bar(sp, x="storey", y="premium_pct", color_discrete_sequence=[TEAL],
                         hover_data={"transactions": ":,"},
                         labels={"storey": "Storey band", "premium_pct": "Like-for-like %",
                                 "transactions": "Sales"})
            fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor="#94a3b8")
            show(fig, 400, legend=False, title="Storey level")
            explain("Higher floors are <b>associated with</b> higher prices per sqm than "
                    "similar flats. Bands with fewer than 30 sales are hidden.")
        with b:
            view = st.segmented_control("Lease view", ["Like-for-like", "Raw price per sqm"],
                                        default="Like-for-like", key="lease_view") \
                or "Like-for-like"
            lp = eda.premium_by(eda.add_lease_band(modern), "lease_band")
            ycol = "premium_pct" if view == "Like-for-like" else "median_psm"
            fig = px.bar(lp, x="lease_band", y=ycol,
                         color_discrete_sequence=[TEAL if ycol == "premium_pct" else SLATE],
                         hover_data={"transactions": ":,"},
                         labels={"lease_band": "Remaining lease (years)", "transactions": "Sales",
                                 ycol: "Like-for-like %" if ycol == "premium_pct"
                                 else "Median price per sqm (SGD)"})
            if ycol == "premium_pct":
                fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor="#94a3b8")
            else:
                fig.update_yaxes(**SGD)
            show(fig, 352, legend=False, title="Remaining lease")
            explain("Switch views to see confounding. <b>Raw:</b> looks U-shaped. "
                    "<b>Like-for-like:</b> less lease goes with lower prices. In older towns "
                    "the typical flat is old too, so this chart understates the gap. The "
                    "<b>Lease decay</b> page compares every band with 90+ year flats.")
        note("<b>Across all data (2017+):</b> floors 1–3 sell about 6% below similar flats and "
             "floors 31–39 about 30–34% above. Flats with under 50 years of lease sell about 7% "
             "below similar flats; 90+ years about 12% above. The raw lease chart misleads "
             "because many old, short-lease flats are in expensive central towns. Location "
             "hides the lease effect. This is <b>confounding</b>.")
        note("<b>Correlation, not causation.</b> High floors are often in newer, taller blocks; "
             "lease length overlaps with flat age, design and condition. This analysis cannot "
             "separate those causes. Milestone 4 models will estimate each factor while "
             "holding the others constant, which is still an estimate, not proof.", "caution")

        st.markdown("### Floor area vs price")
        with st.columns([1, 3])[0]:
            sc_year = year_picker(eda.complete_months(modern), "Year", "sc_year")
        sm = eda.complete_months(eda.filter_data(modern, years=(sc_year, sc_year)))
        sm = sm.sample(min(len(sm), 12000), random_state=7)
        fig = px.scatter(sm, x="floor_area_sqm", y="resale_price", color="flat_type",
                         category_orders={"flat_type": FLAT_TYPE_ORDER},
                         color_discrete_map=FLAT_COLORS, opacity=0.4,
                         hover_data={"town": True, "storey_range": True},
                         labels={"floor_area_sqm": "Floor area (sqm)",
                                 "resale_price": "Resale price (SGD)", "town": "Town",
                                 "storey_range": "Storey", "flat_type": "Flat type"})
        fig.update_traces(marker=dict(size=4))
        fig.update_yaxes(**SGD)
        show(fig, 460)
        explain(f"Each dot is one sale in {sc_year} (random sample of up to 12,000). One year "
                "only, so price changes over time do not blur the picture. Across flat types, "
                "bigger flats cost more. <b>Within</b> one flat type (one colour) prices "
                "spread widely at the same size: location, storey and lease matter more there.")

        st.markdown("### Correlations")
        cols = ["resale_price", "price_per_sqm", "floor_area_sqm", "storey_mid",
                "remaining_lease_years", "lease_commence_year", "year"]
        nice = {"resale_price": "Price", "price_per_sqm": "Price/sqm",
                "floor_area_sqm": "Floor area", "storey_mid": "Storey",
                "remaining_lease_years": "Lease left", "lease_commence_year": "Lease start",
                "year": "Year"}
        corr = eda.correlations(modern, cols).rename(index=nice, columns=nice)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="BrBG", zmin=-1, zmax=1,
                        aspect="auto")
        show(fig, 460, legend=False)
        explain("<b>Spearman correlation:</b> +1 = always rise together, −1 = move in opposite "
                "directions, 0 = no consistent link. It measures association only. These "
                "values pool all selected years and towns, so price correlations partly "
                "reflect the market trend over time and differences between towns.")

# ================================================================ DATA QUALITY

with tab_quality:
    cov = quality["coverage"]
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Rows (all data)", f"{quality['rows']:,}",
        f"{cov['first_month']} – {cov['last_month']}")
    kpi(c2, "Partial month", ", ".join(cov["partial_months"]) or "none",
        f"{cov['partial_month_rows']:,} rows · excluded from trends")
    kpi(c3, "Exact duplicates", f"{quality['warnings']['exact_duplicate_rows']:,}",
        "0.2% · kept and flagged")
    lease_cmp = quality["remaining_lease"]["estimate_vs_official_years"]["resale_2017_onwards"]
    kpi(c4, "Lease estimate error", f"{lease_cmp['mean_absolute_difference']:.2f} yrs",
        "average vs official (2017+)")
    st.caption("This tab always shows the full dataset (filters do not apply).")

    st.markdown("### Coverage by year")
    per_year = pd.DataFrame(cov["per_year"]).T.reset_index(names="year")
    per_year["status"] = (per_year["months"].astype(int) == 12).map(
        {True: "12 months", False: "Missing months"})
    fig = px.bar(per_year, x="year", y="rows", color="status",
                 color_discrete_map={"12 months": TEAL, "Missing months": "#fca5a5"},
                 labels={"rows": "Rows", "year": ""})
    show(fig, 300)
    explain("Rows per year in the dataset, including the partial month. 2026 has all 12 "
            "months listed, but December is only partly registered.")
    note(f"<b>2026 is incomplete.</b> December 2026 has {cov['partial_month_rows']:,} rows so "
         "far (other 2026 months: about 2,100–2,200) because HDB is still registering sales. "
         "It is excluded from all trends, and 2026 is treated as a partial year.", "caution")

    st.markdown("### Date definition change, March 2012")
    bd = eda.date_basis_boundary(df_all)
    bd["date_basis"] = bd["date_basis"].str.title() + " date"
    fig = px.bar(bd, x="month", y="transactions", color="date_basis",
                 color_discrete_map={"Approval date": SLATE, "Registration date": TEAL},
                 labels={"month": "", "transactions": "Transactions per month"})
    show(fig, 300)
    explain("Before March 2012, the month is when the sale was <b>approved</b>; after, when it "
            "was <b>registered</b> (a few weeks later). Monthly volume jumps from about 1,650 "
            "to 2,180 at the switch while the median price stays smooth ($431k vs $441k). "
            "Volume across this date is not like-for-like; price is much less affected.")

    st.markdown("### Unusual records reviewed")
    issues = pd.DataFrame([
        ["Exact duplicates", f"{quality['warnings']['exact_duplicate_rows']:,}",
         "Same month, block, storey band, size, model and price. Plausible: identical flats "
         "in one block often sell together.", "Kept and flagged. Milestone 4 tests impact."],
        ["Floor area over 300 sqm", str(quality["warnings"]["floor_area_outside_25_300_sqm"]),
         "Both are TERRACE flats in Kallang/Whampoa (rare ground-level HDB terraces); the same "
         "blocks have other large units.", "Genuine. Kept."],
        ["Official lease vs lease start year", "1",
         "Blk 37 Teban Gdns Rd (Jan 2025): lease start 1981, but official remaining lease "
         "fits a 1966 start, as in a 2015 sale from the same block.",
         "Likely source error. Use official lease."],
        ["Sold before lease start year", str(quality["warnings"]["sold_before_lease_start"]),
         "1991–2011 only (approval-date era), 1–2 years early.", "Recording difference. Kept."],
        ["Price outliers (robust z > 5)", "941",
         "0.1% of rows. Over half are TERRACE flats; most others are 1990s STANDARD or "
         "IMPROVED flats.", "Plausible. Kept; reviewed in modelling."],
    ], columns=["Check", "Rows", "Finding", "Decision"])
    st.table(issues.set_index("Check"))

# ================================================================ METHOD & LIMITATIONS

with tab_about:
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            ### Method
            - **Medians, not means.** A few very expensive flats pull averages up.
            - **Partial months excluded** from trends; periods with missing months are marked.
            - **Price per sqm** removes the effect of flat size.
            - **One year at a time** for snapshot comparisons (towns, flat types, floor area),
              so prices from different years are never mixed.
            - **Like-for-like %** compares a flat with the median for the same town, flat type
              and year, to reduce confounding.
            - **2017 onwards** for storey and lease analysis (consistent storey bands and
              official lease).
            - **Spearman correlation** for relationships that are not straight lines.

            ### Correlation vs causation
            Every pattern here is an **association** in historical sales. A pattern can be
            caused by a third factor (**confounding**). Example: short-lease flats look
            expensive per sqm until you compare within the same town, because many of them
            are in expensive central towns.
            """
        )
    with right:
        st.markdown(
            """
            ### Data limitations
            - **December 2026 is incomplete** (still being registered). Excluded from trends.
            - **March 2012:** months switch from approval date to registration date. Volume
              across that date is not like-for-like.
            - **Prices are nominal** (not adjusted for inflation).
            - **Storey bands** are 5 floors wide in 2012–2014 and 3 floors otherwise. Exact
              floors are not published.
            - **Remaining lease before 2015 is estimated** from the lease start year. Checked
              against official values from 2015 onwards, the average error is 0.25–0.55 years.
            - **Location is town-level only.** No coordinates, MRT distance or amenities.
            - **Map is approximate** for Kallang/Whampoa and Central Area.
            - **No flat condition, renovation or unit-level details.**
            - **Small groups** (fewer than 30 sales) give unreliable medians and are marked.

            ### Source
            Contains information from the HDB Resale Flat Prices datasets, the HDB Resale
            Price Index and the URA Master Plan 2019 Planning Area Boundary, accessed from
            data.gov.sg, made available under the
            [Singapore Open Data Licence v1.0](https://data.gov.sg/open-data-licence).
            Independent project, not endorsed by any government agency.
            """
        )
