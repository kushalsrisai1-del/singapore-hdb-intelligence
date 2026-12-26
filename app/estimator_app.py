"""HDB Resale Price Estimator (Milestone 6).

Run from the project root:
    streamlit run app/estimator_app.py --server.port 8504

Uses only the selected 8-input model (reports/selected_model/metadata.json). The model is
never retrained here.
"""

from __future__ import annotations

import calendar
from datetime import date

import notices
import pandas as pd
import plotly.graph_objects as go
import shared_data
import streamlit as st

from hdb import config
from hdb import estimator as ES
from hdb import explain as X
from hdb import features as F
from hdb.predict import FlatDetails
from hdb.selection import load_selected

st.set_page_config(page_title="HDB Resale Price Estimator", page_icon="🏠", layout="wide")
notices.render_if_standalone()  # the full app has already drawn them

TEAL, RED, BLUE, SLATE = "#0f766e", "#dc2626", "#2563eb", "#64748b"

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
    h1 {font-size: 1.9rem !important; font-weight: 700 !important; margin-bottom: 0 !important;}
    h3 {font-size: 1.12rem !important; font-weight: 650 !important; margin-top: 1.2rem !important;}
    .subtitle {color: #475569; font-size: 0.95rem; margin: 0.2rem 0 1rem 0;}
    .badge {display: inline-block; background: #ccfbf1; color: #115e59; font-size: 0.72rem;
            font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: 8px;
            vertical-align: middle;}
    .result {background: linear-gradient(135deg, #0f766e 0%, #115e59 100%); color: white;
             border-radius: 14px; padding: 22px 24px; margin-bottom: 14px;}
    .result .label {font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em;
                    opacity: 0.85; font-weight: 600;}
    .result .price {font-size: 2.6rem; font-weight: 750; line-height: 1.15; margin: 4px 0;}
    .result .range {font-size: 0.95rem; opacity: 0.95;}
    .result .meta {font-size: 0.8rem; opacity: 0.8; margin-top: 8px;}
    .kpi {background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px;
          height: 100%;}
    .kpi .label {font-size: 0.72rem; color: #64748b; text-transform: uppercase;
                 letter-spacing: 0.05em; font-weight: 600;}
    .kpi .value {font-size: 1.25rem; font-weight: 700; color: #0f172a; margin-top: 2px;}
    .kpi .sub {font-size: 0.78rem; color: #64748b;}
    .explain {color: #475569; font-size: 0.86rem; line-height: 1.45; margin: -0.3rem 0 0.6rem 0;}
    .insight {background: #f0fdfa; border-left: 4px solid #0f766e; padding: 10px 14px;
              border-radius: 6px; margin: 6px 0 12px 0; font-size: 0.9rem; line-height: 1.5;}
    .caution {background: #fffbeb; border-left: 4px solid #b45309; padding: 10px 14px;
              border-radius: 6px; margin: 6px 0 12px 0; font-size: 0.9rem; line-height: 1.5;}
    .placeholder {border: 2px dashed #cbd5e1; border-radius: 14px; padding: 40px 24px;
                  text-align: center; color: #64748b;}
    .factor-up {color: #0f766e; font-weight: 600;}
    .factor-down {color: #b91c1c; font-weight: 600;}
    [data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e2e8f0;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- resources (cached)

@st.cache_resource(show_spinner="Loading model…")
def load_model():
    model, meta = load_selected()
    background = pd.read_parquet(config.REPORTS_DIR / "xai" / "background.parquet")
    return model, meta, X.ModelExplainer(model, background)


def load_data():
    """Shared read-only data (one copy for all visitors; see shared_data.py)."""
    return shared_data.model_data(), shared_data.price_index()


@st.cache_resource
def load_options():
    data, _ = load_data()
    _, meta, _ = load_model()
    return ES.form_options(data, meta), ES.error_quantiles()


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}'
                 f'</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def note(text, kind="insight"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def money(v: float) -> str:
    return f"${v:,.0f}"


model, meta, explainer = load_model()
data, rpi = load_data()
opts, quant = load_options()
today = date.today()

with st.sidebar:
    st.markdown("### 🏠 HDB Price Estimator")
    st.caption("Estimate a resale price")
    st.caption(f"**Model:** {meta['name']}. Trained on 2017–2025 resale transactions.")
    st.caption("**Accuracy (2026 test, Jan–Nov):** half of estimates within 3.6% of the "
               "actual price; 89% within ±10%.")
    st.caption(f"**Data up to:** {opts.latest_month:%B %Y} (complete months).")
    st.divider()
    st.caption("Estimates are statistical summaries of past sales, **not** HDB valuations "
               "or guaranteed prices.")

st.markdown('<h1>HDB Resale Price Estimator <span class="badge">8-INPUT MODEL</span></h1>',
            unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter a flat\'s details to get an estimated resale price, '
            "a likely range, and the main reasons behind the estimate.</div>",
            unsafe_allow_html=True)

left, right = st.columns([1, 1.45], gap="large")

# ================================================================ inputs

with left:
    st.markdown("### Flat details")
    town = st.selectbox("Town", opts.towns, index=opts.towns.index("TAMPINES"),
                        format_func=ES.display_name, key="town")
    c1, c2 = st.columns(2)
    flat_type = c1.selectbox("Flat type", opts.flat_types,
                             index=opts.flat_types.index("4 ROOM"),
                             format_func=ES.display_name, key="flat_type")
    models = opts.models_by_type.get(flat_type, [])
    flat_model = c2.selectbox(
        "Flat model", models, index=models.index("MODEL A") if "MODEL A" in models else 0,
        format_func=ES.display_name, key=f"flat_model_{flat_type}",
        help="Only models sold as this flat type in 2017–2025 are listed.")

    stats = opts.area_stats.loc[flat_type]
    c3, c4 = st.columns(2)
    floor_area = c3.number_input(
        "Floor area (sqm)", min_value=20.0, max_value=400.0, value=float(round(stats["median"])),
        step=1.0, key=f"area_{flat_type}",
        help=f"Typical {flat_type.lower()}: {stats['p5']:.0f}–{stats['p95']:.0f} sqm.")
    storey = c4.selectbox("Storey range", opts.storey_ranges,
                          index=opts.storey_ranges.index("07 TO 09"),
                          format_func=lambda s: "floors {}–{}".format(*ES.parse_storey_range(s)),
                          key="storey")

    c5, c6 = st.columns(2)
    sale_years = list(range(F.MODEL_START_YEAR, today.year + 1))
    sale_year = c5.selectbox("Sale year", sale_years, index=len(sale_years) - 1, key="sale_year")
    last_month = today.month if sale_year == today.year else 12
    sale_month_num = c6.selectbox("Sale month", list(range(1, last_month + 1)),
                                  index=last_month - 1,
                                  format_func=lambda m: calendar.month_name[m],
                                  key=f"sale_month_{sale_year}")
    sale_month = pd.Timestamp(year=sale_year, month=sale_month_num, day=1)

    lease_start = st.number_input(
        "Lease start year", min_value=1960, max_value=sale_year,
        value=min(opts.lease_median.get(flat_type, 1995), sale_year), step=1,
        key=f"lease_{flat_type}",
        help="The year the flat's 99-year lease began (lease commencement date).")
    rem = ES.remaining_lease_years(int(lease_start), sale_month)
    st.caption(f"Remaining lease at sale: about **{rem:.0f} years** "
               "(shown for information; not a model input).")

    clicked = st.button("Estimate price", type="primary", width="stretch", key="go")

lo_floor, hi_floor = ES.parse_storey_range(storey)
details = FlatDetails(town, flat_type, flat_model, float(floor_area), lo_floor, hi_floor,
                      int(lease_start), sale_month)
current = (town, flat_type, flat_model, float(floor_area), storey, int(lease_start),
           sale_month.isoformat())

if clicked:
    try:
        with st.spinner("Estimating and explaining…"):
            est = ES.estimate(model, explainer, details, rpi, meta, opts, quant)
        st.session_state["result"] = {"inputs": current, "details": details,
                                      "estimate": est, "error": None}
    except ValueError as exc:
        st.session_state["result"] = {"inputs": current, "estimate": None, "error": str(exc)}

# ================================================================ results

with right:
    res = st.session_state.get("result")
    if res is None:
        st.markdown('<div class="placeholder"><b>Your estimate will appear here.</b><br>'
                    "Fill in the flat details and press <b>Estimate price</b>.</div>",
                    unsafe_allow_html=True)
        st.stop()
    if res["inputs"] != current:
        st.info("You changed the details. Press **Estimate price** to update the estimate.")
    if res["error"]:
        st.error(f"Please check the details: {res['error']}")
        st.stop()

    est: ES.Estimate = res["estimate"]
    details = res["details"]  # what was estimated, even if the form has changed since
    st.markdown(
        f'<div class="result"><div class="label">Estimated resale price</div>'
        f'<div class="price" data-testid="estimate-value">{money(est.price)}</div>'
        f'<div class="range">Likely range: {money(est.range_low)} – {money(est.range_high)}</div>'
        f'<div class="meta">The range covers {quant["coverage"] * 100:.0f}% of errors on 2025 '
        f"validation sales. {est.model_input.notes[0]}</div></div>",
        unsafe_allow_html=True)

    for w in est.warnings:
        note("⚠ " + w, "caution")

    k1, k2, k3 = st.columns(3)
    psm = est.price / details.floor_area_sqm
    kpi(k1, "Per square metre", money(psm), f"{details.floor_area_sqm:.0f} sqm")
    kpi(k2, "Remaining lease", f"{est.remaining_lease:.0f} yrs", "approximate, at sale date")
    kpi(k3, "Sale date", f"{details.sale_month:%b %Y}", "registration month")

    # ---------------- explanation
    st.markdown("### Why this estimate?")
    up, down = ES.factor_sentences(est.steps, details)
    a, b = st.columns(2)
    a.markdown("**Raised the estimate**" + "".join(
        f"<div class='factor-up'>▲ {s}</div>" for s in up) if up else "**Raised:** none",
        unsafe_allow_html=True)
    b.markdown("**Lowered the estimate**" + "".join(
        f"<div class='factor-down'>▼ {s}</div>" for s in down) if down else "**Lowered:** none",
        unsafe_allow_html=True)

    steps = est.steps
    labels = ["Average flat"] + steps["label"].tolist() + ["This flat"]
    fig = go.Figure(go.Waterfall(
        x=labels, measure=["absolute"] + ["relative"] * len(steps) + ["total"],
        y=[est.base_price] + steps["dollar_effect"].tolist() + [0],
        text=[money(est.base_price)] + [f"{v:+,.0f}" for v in steps["dollar_effect"]]
        + [money(est.price)], textposition="outside",
        increasing=dict(marker_color=TEAL), decreasing=dict(marker_color=RED),
        totals=dict(marker_color=BLUE), connector=dict(line=dict(color="#cbd5e1"))))
    path = est.base_price + steps["dollar_effect"].cumsum()
    lo_y = min(est.base_price, est.price, path.min())
    hi_y = max(est.base_price, est.price, path.max())
    fig.update_layout(template="plotly_white", height=400, margin=dict(l=10, r=10, t=20, b=10),
                      font=dict(family="Inter, Segoe UI, sans-serif", size=12),
                      showlegend=False)
    fig.update_yaxes(range=[lo_y * 0.85, hi_y * 1.1], tickprefix="$", tickformat=",.0f",
                     gridcolor="#eef2f7")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.markdown(
        f'<div class="explain">Starts from the model\'s average estimate for a reference group '
        f"of 2017–2025 sales ({money(est.base_price)}). Each bar shows how one detail of this "
        "flat moved the estimate: green up, red down. The steps add up exactly to the estimate. "
        "These describe how <b>the model</b> reasons. They are not guaranteed real-world price "
        "differences.</div>", unsafe_allow_html=True)

    # ---------------- context
    comps = ES.comparable_sales(data, details)
    closest = comps.head(ES.CLOSEST)
    with st.expander(f"Recent similar sales in {ES.display_name(details.town)} "
                     f"({len(comps)} {details.flat_type.lower()} flats within ±10 sqm, last 12 "
                     "months)", expanded=True):
        if comps.empty:
            st.write("No similar sales in the last 12 months of data.")
        else:
            sentence = ES.compare_with_sales(est.price, closest)
            st.markdown((f"**Closest {len(closest)} sales** by size, model, lease, floor and date. "
                         + (sentence or "Too few sales to compare with the estimate.")
                         ).replace("$", "\\$"))
            if details.sale_month < data["month"].max() - pd.DateOffset(months=11):
                st.caption("⚠ Your sale date is earlier than these sales, so market changes "
                           "explain part of any difference.")
            st.caption("Real transactions for context. They are not used to make the estimate.")
            show = closest.assign(month=closest["month"].dt.strftime("%b %Y"))
            order = ["month", "resale_price", *[c for c in show if c not in
                                                ("month", "resale_price")]]
            st.dataframe(show[order], hide_index=True, width="stretch", column_config={
                "month": "Month", "block": "Block", "street_name": "Street",
                "storey_range": "Storey", "floor_area_sqm": st.column_config.NumberColumn(
                    "Sqm", format="%.0f"), "flat_model": "Model",
                "lease_commence_year": st.column_config.NumberColumn("Lease start",
                                                                     format="%d"),
                "resale_price": st.column_config.NumberColumn("Price", format="$%,.0f")})

    with st.expander("About this estimate and its limits"):
        st.markdown(
            f"""
            - **Model:** Gradient Boosting using 8 details: town, flat type, flat model, floor
              area, storey, lease start year, sale date and the latest published HDB Resale
              Price Index from the quarter before the sale.
            - **Accuracy:** on 2026 sales it had not seen (Jan–Nov), half of the estimates were
              within 3.6% of the actual price and 89% within ±10%. Individual flats can still be
              off by more than 20%.
            - **Not known to the model:** exact location within the town, condition, renovation,
              view, facing and nearby amenities.
            - **Newer flats** (lease start after {opts.max_lease_in_training}) and **rare flat
              types** are harder to estimate.
            - **Market changes:** the model reacts to market turns with a delay.
            - **Not an official valuation.** HDB's valuation process is separate.
            """)
