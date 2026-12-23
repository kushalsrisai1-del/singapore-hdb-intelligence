"""Model explanations page (built in Milestone 5).

Run from the project root after `python -m hdb.explain_report`:
    streamlit run app/xai_app.py --server.port 8503

Model explanations page of the public app (also runnable on its own).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shared_data
import streamlit as st

from hdb import config
from hdb import explain as X
from hdb import features as F
from hdb.selection import load_selected

st.set_page_config(page_title="HDB Intelligence · Explanations", page_icon="🔍", layout="wide")

XAI = config.REPORTS_DIR / "xai"
TEAL, AMBER, RED, SLATE, BLUE = "#0f766e", "#b45309", "#dc2626", "#64748b", "#2563eb"
SGD = {"tickprefix": "$", "tickformat": ",.0f"}
NUMERIC = ["floor_area_sqm", "storey_mid", "remaining_lease_years", "lease_commence_year",
           "time_index", "rpi_lag1"]

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1320px;}
    h1 {font-size: 1.9rem !important; font-weight: 700 !important; margin-bottom: 0 !important;}
    h3 {font-size: 1.15rem !important; font-weight: 650 !important; margin-top: 1.4rem !important;}
    .subtitle {color: #475569; font-size: 0.95rem; margin: 0.2rem 0 0.9rem 0;}
    .badge {display: inline-block; background: #e0e7ff; color: #3730a3; font-size: 0.72rem;
            font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: 8px;
            vertical-align: middle;}
    .kpi {background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px;
          height: 100%;}
    .kpi .label {font-size: 0.74rem; color: #64748b; text-transform: uppercase;
                 letter-spacing: 0.05em; font-weight: 600;}
    .kpi .value {font-size: 1.5rem; font-weight: 700; color: #0f172a; margin-top: 4px;}
    .kpi .sub {font-size: 0.8rem; color: #64748b; margin-top: 2px;}
    .explain {color: #475569; font-size: 0.86rem; line-height: 1.45; margin: -0.4rem 0 0.6rem 0;}
    .insight {background: #f0fdfa; border-left: 4px solid #0f766e; padding: 10px 14px;
              border-radius: 6px; margin: 6px 0 14px 0; font-size: 0.9rem; line-height: 1.5;}
    .caution {background: #fffbeb; border-left: 4px solid #b45309; padding: 10px 14px;
              border-radius: 6px; margin: 6px 0 14px 0; font-size: 0.9rem; line-height: 1.5;}
    .chip {display: inline-block; background: #fff7ed; color: #9a3412; border: 1px solid #fed7aa;
           font-size: 0.78rem; padding: 3px 10px; border-radius: 999px; margin: 0 6px 6px 0;}
    .factor-up {color: #0f766e; font-weight: 600;}
    .factor-down {color: #b91c1c; font-weight: 600;}
    .stTabs [data-baseweb="tab-list"] {gap: 2px; border-bottom: 1px solid #e2e8f0;}
    .stTabs [data-baseweb="tab"] {padding: 10px 16px; font-weight: 600;}
    [data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e2e8f0;}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}'
                 f'</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def note(text, kind="insight"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def explain_text(text):
    st.markdown(f'<div class="explain">{text}</div>', unsafe_allow_html=True)


def show(fig, height=420, legend=True, title=None):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=10, r=10, t=50 if title else 30, b=10),
        title=dict(text=title, x=0, font=dict(size=14, color="#334155")) if title else None,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12.5, color="#1f2937"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="")
        if legend else None, showlegend=legend, hoverlabel=dict(bgcolor="white"))
    fig.update_yaxes(gridcolor="#eef2f7")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def money(v):
    return f"${v:,.0f}"


def describe_input(feature: str, value) -> str:
    if feature == "time_index":
        y, m = divmod(int(value), 12)
        return pd.Timestamp(year=F.MODEL_START_YEAR + y, month=m + 1, day=1).strftime("%b %Y")
    if feature == "floor_area_sqm":
        return f"{value:.0f} sqm"
    if feature == "storey_mid":
        return f"around floor {value:.0f}"
    if feature == "remaining_lease_years":
        return f"{value:.1f} years left"
    if feature == "lease_commence_year":
        return f"{value:.0f}"
    if feature == "rpi_lag1":
        return f"{value:.1f}"
    return str(value).title()


# ---------------------------------------------------------------- data (cached)

@st.cache_data
def load_reports():
    needed = ["xai_summary.json", "shap_values_2026_sample.parquet", "examples.json"]
    if any(not (XAI / n).exists() for n in needed):
        return None
    return {
        "summary": json.loads((XAI / "xai_summary.json").read_text("utf-8")),
        "shap": pd.read_parquet(XAI / "shap_values_2026_sample.parquet"),
        "gi": pd.read_csv(XAI / "global_importance_shap.csv"),
        "perm": pd.read_csv(XAI / "permutation_importance_2025.csv"),
        "perm_train": pd.read_csv(XAI / "permutation_importance_train_sample.csv"),
        "corr": pd.read_csv(XAI / "correlation_vs_importance.csv"),
        "overlap": pd.read_csv(XAI / "overlap_experiments.csv"),
        "areas": pd.read_csv(XAI / "floor_area_by_flat_type.csv"),
        "cat_town": pd.read_csv(XAI / "category_effect_town.csv"),
        "cat_type": pd.read_csv(XAI / "category_effect_flat_type.csv"),
        "examples": json.loads((XAI / "examples.json").read_text("utf-8")),
    }


@st.cache_resource(show_spinner="Loading model…")
def load_explainer():
    model, _meta = load_selected()  # the currently selected model, checked against metadata
    background = pd.read_parquet(XAI / "background.parquet")
    return X.ModelExplainer(model, background)


def load_test() -> pd.DataFrame:
    return shared_data.test_2026()  # shared read-only copy


@st.cache_data(show_spinner="Calculating exact explanation…")
def explain_row(row_json: str) -> dict:
    """Exact SHAP for one flat. Cached, so repeat views are instant."""
    row = pd.DataFrame([json.loads(row_json)])
    expl = load_explainer().explain(row)
    return {"base": expl.base_price, "pred": float(expl.predicted_price[0]),
            "steps": X.dollar_steps(expl, 0).to_dict("records"),
            "check": expl.additivity_error()}


R = load_reports()
if R is None:
    st.error("Explanation results not found. Run `python -m hdb.explain_report` first.")
    st.stop()
S = R["summary"]

with st.sidebar:
    st.markdown("### 🔍 Model explanations")
    st.caption("How the selected model reasons")
    st.caption(f"**Model explained:** {S['model']['name']}, trained on 2017–2025 "
               f"({len(S['model']['inputs'])} inputs). Explanations for the earlier 9-input "
               "model are archived in reports/archive/.")
    st.caption(f"**Baseline:** average estimate for {S['checks']['background']}: "
               f"{money(S['checks']['baseline_price'])}.")
    st.divider()
    st.caption("Explanations describe how **the model** reaches its estimate. They are not "
               "proof of what causes real prices, and estimates are not HDB valuations.")

st.markdown('<h1>Why does the model predict this price? <span class="badge">EXACT SHAP'
            "</span></h1>", unsafe_allow_html=True)
st.markdown('<div class="subtitle">Global importance, SHAP explanations and worked examples '
            "for the selected Gradient Boosting model.</div>", unsafe_allow_html=True)
st.markdown('<span class="chip">⚠ Explains the model, not the housing market</span>'
            '<span class="chip">⚠ Importance ≠ causation</span>'
            '<span class="chip">⚠ Estimates are not valuations</span>', unsafe_allow_html=True)

tabs = st.tabs(["Global importance", "SHAP summary", "Explain a prediction",
                "Overlapping inputs", "Limitations", "How it works"])

# ================================================================ global importance

with tabs[0]:
    gi, perm = R["gi"], R["perm"]
    a, b = st.columns(2)
    with a:
        g = gi.sort_values("approx_pct_effect")
        fig = px.bar(g, x="approx_pct_effect", y="label", orientation="h",
                     color_discrete_sequence=[TEAL],
                     labels={"approx_pct_effect": "Typical effect on an estimate (%)",
                             "label": ""})
        fig.update_xaxes(ticksuffix="%")
        show(fig, 400, legend=False, title="SHAP: how much each input moves estimates")
        explain_text("Average size of each input's effect on 300 real 2026 estimates, up or "
                     "down, compared with the baseline. Bigger bar = the model's estimate "
                     "depends more on that input.")
    with b:
        where = st.segmented_control(
            "Measured on", ["2025 validation", "2017–2024 sample"], default="2025 validation",
            key="perm_on") or "2025 validation"
        src = perm if where == "2025 validation" else R["perm_train"]
        p = src[src["kind"] == "single"].sort_values("mae_increase")
        fig = px.bar(p, x="mae_increase", y="label", orientation="h",
                     error_x="mae_increase_std", color_discrete_sequence=[AMBER],
                     labels={"mae_increase": "Increase in average error (SGD)", "label": ""})
        fig.update_xaxes(**SGD)
        show(fig, 352, legend=False, title="Permutation: error increase when an input is "
                                           "scrambled")
        explain_text("Each input is randomly shuffled. If the error grows a lot, the model "
                     "relies on that input. Thin lines show variation across 5 shuffles. "
                     "<b>2025 validation</b> uses unseen sales but only one year, so sale date "
                     "and price index show 0: every 2025 date lies after the training period "
                     "and the model treats them all alike. <b>2017–2024 sample</b> spans many "
                     "years and shows the model's reliance on time, but uses sales the model "
                     "was trained on.")
    st.markdown("### Inputs that share information")
    pg = perm[perm["kind"] == "group"]
    singles = perm.set_index("input")["mae_increase"]
    rows = []
    for _, r in pg.iterrows():
        parts = r["columns"].split("+")
        alone = sum(singles.get(X.FEATURE_LABELS[c], 0) for c in parts)
        rows.append({"Group": r["input"], "Shuffled together": money(r["mae_increase"]),
                     "Sum when shuffled one at a time": money(alone)})
    st.table(pd.DataFrame(rows).set_index("Group"))
    explain_text("When two inputs carry similar information, shuffling one alone hurts "
                 "little because the model can lean on the other. Shuffling both together "
                 "shows their combined importance.")
    note("<b>Correlation vs importance.</b> Correlation measures whether an input and the "
         "price rise together on their own. Importance measures how much <b>this model</b> "
         "relies on the input after taking all other inputs into account. Neither proves "
         "that an input <b>causes</b> prices to change.")
    c = R["corr"].copy()
    c["shap_rank"] = c["feature"].map({f: i + 1 for i, f in enumerate(gi["feature"])})
    st.dataframe(c[["label", "spearman_with_price", "shap_rank"]], hide_index=True,
                 width="stretch", column_config={
                     "label": "Input",
                     "spearman_with_price": st.column_config.NumberColumn(
                         "Correlation with price (2025)", format="%.2f"),
                     "shap_rank": st.column_config.NumberColumn("SHAP importance rank (of 9)")})

# ================================================================ SHAP summary

with tabs[1]:
    sv = R["shap"]
    order = R["gi"]["feature"].tolist()
    rng = np.random.default_rng(0)
    fig = go.Figure()
    for k, f in enumerate(order[::-1]):
        eff = (np.exp(sv[f"shap_{f}"]) - 1) * 100
        y = k + rng.uniform(-0.32, 0.32, len(sv))
        if f in NUMERIC:
            vals = sv[f].astype(float)
            fig.add_scatter(x=eff, y=y, mode="markers", showlegend=False,
                            marker=dict(size=5, color=vals.rank(pct=True), colorscale="RdBu_r",
                                        cmin=0, cmax=1, opacity=0.75,
                                        colorbar=dict(title="Input value", tickvals=[0, 1],
                                                      ticktext=["Low", "High"], len=0.6)
                                        if k == 0 else None, showscale=k == 0),
                            customdata=np.c_[vals], hovertemplate=f"{X.FEATURE_LABELS[f]}: "
                            "%{customdata[0]:.1f}<br>Effect: %{x:+.1f}%<extra></extra>")
        else:
            fig.add_scatter(x=eff, y=y, mode="markers", showlegend=False,
                            marker=dict(size=5, color=SLATE, opacity=0.55),
                            customdata=np.c_[sv[f].astype(str)],
                            hovertemplate=f"{X.FEATURE_LABELS[f]}: %{{customdata[0]}}<br>"
                            "Effect: %{x:+.1f}%<extra></extra>")
    fig.add_vline(x=0, line_color="#334155")
    fig.update_yaxes(tickvals=list(range(len(order))),
                     ticktext=[X.FEATURE_LABELS[f] for f in order[::-1]], gridcolor="#f1f5f9")
    fig.update_xaxes(title="Effect on the estimate (%), compared with the baseline",
                     ticksuffix="%")
    show(fig, 520, legend=False, title="SHAP summary: 300 real 2026 sales")
    explain_text("Each dot is one sale. Position = how much that input pushed its estimate up "
                 "(right) or down (left). Colour = the input's value (red high, blue low; "
                 "grey = category such as town). Example: red dots for storey on the right "
                 "mean higher floors pushed estimates up.")

    st.markdown("### How one input's value relates to its effect")
    pick = st.selectbox("Input", [f for f in order if f in NUMERIC],
                        format_func=X.FEATURE_LABELS.get, key="dep")
    fig = px.scatter(sv, x=pick, y=(np.exp(sv[f"shap_{pick}"]) - 1) * 100, color="flat_type",
                     opacity=0.7, labels={pick: X.FEATURE_LABELS[pick], "y": "Effect (%)",
                                          "flat_type": "Flat type"})
    fig.add_hline(y=0, line_color="#94a3b8")
    fig.update_yaxes(ticksuffix="%")
    show(fig, 380)
    explain_text("Shows the <b>direction</b> of the effect in the model: whether higher values "
                 "of this input go with higher or lower estimates, and whether the pattern "
                 "is a straight line or a curve.")

    a, b = st.columns(2)
    with a:
        ct = R["cat_town"].sort_values("pct_effect")
        fig = px.bar(ct, x="pct_effect", y="town", orientation="h",
                     color=np.where(ct["pct_effect"] >= 0, "up", "down"),
                     color_discrete_map={"up": TEAL, "down": RED},
                     hover_data={"size": True}, labels={"pct_effect": "Average effect (%)",
                                                        "town": "", "size": "Sales"})
        fig.update_xaxes(ticksuffix="%")
        show(fig, 620, legend=False, title="Average town effect")
        explain_text("Hover to see how many of the 300 sampled sales are in each town. Towns "
                     "with only 1–5 sales (e.g. Bukit Timah, Marine Parade, Central Area) give "
                     "rough averages.")
    with b:
        cf = R["cat_type"].sort_values("pct_effect")
        fig = px.bar(cf, x="pct_effect", y="flat_type", orientation="h",
                     color=np.where(cf["pct_effect"] >= 0, "up", "down"),
                     color_discrete_map={"up": TEAL, "down": RED},
                     hover_data={"size": True}, labels={"pct_effect": "Average effect (%)",
                                                        "flat_type": "", "size": "Sales"})
        fig.update_xaxes(ticksuffix="%")
        show(fig, 320, legend=False, title="Average flat type effect")
        explain_text("Average effect of the category itself, after floor area and other inputs "
                     "are accounted for. A flat type effect near 0 means floor area already "
                     "tells the model most of what flat type would. Groups with few sales in "
                     "the 300-sale sample are less reliable.")

# ================================================================ individual

with tabs[2]:
    examples = R["examples"]
    mode = st.segmented_control("Choose a flat", ["Worked examples", "Any 2026 sale"],
                                default="Worked examples", key="mode") or "Worked examples"
    if mode == "Worked examples":
        name = st.selectbox("Example", [e["example"] for e in examples], key="ex")
        e = next(x for x in examples if x["example"] == name)
        row = {**e["inputs"]}
        actual, month = e["actual_price"], e["month"]
    else:
        test = load_test()
        c1, c2, c3 = st.columns(3)
        town = c1.selectbox("Town", sorted(test["town"].unique()), key="t_town",
                            index=sorted(test["town"].unique()).index("TAMPINES"))
        types = sorted(test.loc[test["town"] == town, "flat_type"].unique())
        ftype = c2.selectbox("Flat type", types, key="t_type",
                             index=types.index("4 ROOM") if "4 ROOM" in types else 0)
        cand = test[(test["town"] == town) & (test["flat_type"] == ftype)].reset_index(drop=True)
        k = c3.number_input(f"Sale number (1–{len(cand)})", 1, len(cand), 1, key="t_k") - 1
        r = cand.iloc[int(k)]
        row = {f: (r[f] if isinstance(r[f], str) else float(r[f]))
               for f in load_explainer().features}
        actual, month = float(r["resale_price"]), r["month"].strftime("%Y-%m")

    res = explain_row(json.dumps(row, sort_keys=True))
    steps = pd.DataFrame(res["steps"])
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Starting point (baseline)", money(res["base"]), "average estimate, reference flats")
    kpi(c2, "Model estimate", money(res["pred"]), f"sale registered {month}")
    kpi(c3, "Actual price", money(actual),
        f"estimate {(res['pred'] / actual - 1) * 100:+.1f}% vs actual")
    kpi(c4, "Check: adds up", "✓" if res["check"] < 1e-6 else "✗",
        "baseline + all effects = estimate")

    labels = ["Baseline"] + steps["label"].tolist() + ["Estimate"]
    fig = go.Figure(go.Waterfall(
        x=labels, measure=["absolute"] + ["relative"] * len(steps) + ["total"],
        y=[res["base"]] + steps["dollar_effect"].tolist() + [0],
        text=[money(res["base"])] + [f"{v:+,.0f}" for v in steps["dollar_effect"]]
        + [money(res["pred"])], textposition="outside",
        increasing=dict(marker_color=TEAL), decreasing=dict(marker_color=RED),
        totals=dict(marker_color=BLUE), connector=dict(line=dict(color="#cbd5e1"))))
    lo = min(res["base"], res["pred"], res["base"] + steps["dollar_effect"].cumsum().min())
    hi = max(res["base"], res["pred"], res["base"] + steps["dollar_effect"].cumsum().max())
    fig.update_yaxes(range=[lo * 0.85, hi * 1.1], **SGD)
    show(fig, 460, legend=False, title="How the estimate is built, step by step")
    explain_text("Start from the baseline (the model's average estimate for a reference "
                 "sample of 2017–2025 sales). Each bar shows how one input moved the estimate "
                 "for this flat: green up, red down. The steps add up exactly to the final "
                 "estimate. Largest effects come first.")

    up = steps[steps["dollar_effect"] > 0]
    down = steps[steps["dollar_effect"] < 0]

    def lines(df, cls):
        items = []
        for _, r in df.iterrows():
            value = describe_input(r["feature"], row[r["feature"]])
            items.append(f"<li><span class='{cls}'>{r['label']}</span> ({value}): "
                         f"{r['pct_effect']:+.1f}% ({r['dollar_effect']:+,.0f})</li>")
        return "".join(items)

    a, b = st.columns(2)
    a.markdown("**Raised the estimate**<ul>" + (lines(up, "factor-up") or "<li>None</li>")
               + "</ul>", unsafe_allow_html=True)
    b.markdown("**Lowered the estimate**<ul>" + (lines(down, "factor-down") or "<li>None</li>")
               + "</ul>", unsafe_allow_html=True)
    note("These effects describe how <b>the model</b> arrived at its estimate, compared with "
         "an average reference flat. They are not guaranteed real-world price differences. "
         "Changing one input in reality (e.g. a higher floor) may not change the price by "
         "exactly this amount.", "caution")
    if row.get("lease_commence_year", 0) > 2021:
        note("This flat's lease started after 2021, newer than any flat in the training data. "
             "The model has to guess from older flats, so this estimate is less reliable.",
             "caution")

# ================================================================ overlap

with tabs[3]:
    ov = R["overlap"]
    piv = ov.pivot(index="feature_set", columns="validation_year", values="mae")
    piv = piv.loc[ov["feature_set"].drop_duplicates()]
    long = piv.reset_index().melt(id_vars="feature_set", var_name="year", value_name="mae")
    long["year"] = long["year"].astype(str)
    fig = px.bar(long, x="feature_set", y="mae", color="year", barmode="group",
                 color_discrete_sequence=[SLATE, TEAL, AMBER],
                 labels={"feature_set": "", "mae": "Validation MAE (SGD)", "year":
                         "Validation year"})
    fig.update_yaxes(**SGD)
    show(fig, 400, title="Does removing an overlapping input help? (lower is better)")
    explain_text("Each model was trained only on years before the validation year (e.g. "
                 "2017–2022 → tested on 2023). The 2026 test year was not used.")
    base = piv.iloc[0]  # first row = the selected model
    tbl = pd.DataFrame({f"{y} MAE": piv[y].map(money) for y in piv.columns})
    tbl["Average change vs original"] = [f"{((piv.loc[i] / base - 1) * 100).mean():+.1f}%"
                                         for i in piv.index]
    st.table(tbl)
    oi = S["overlap_info"]
    a, b = st.columns(2)
    with a:
        r2 = oi["remaining_lease_from_lease_start_and_date"]
        note(f"<b>Remaining lease vs lease start year:</b> remaining lease can be calculated "
             f"from lease start year and sale date with R² = {r2['r2']:.4f} (average gap "
             f"{r2['mae_years']:.2f} years). They carry almost the same information.")
    with b:
        fa = oi["flat_type_from_floor_area"]
        note(f"<b>Flat type vs floor area:</b> floor area alone identifies the flat type for "
             f"{fa['accuracy_2025'] * 100:.1f}% of 2025 sales (vs "
             f"{fa['majority_class_accuracy_2025'] * 100:.1f}% by always guessing the most "
             "common type). They overlap strongly but not completely.")
    st.dataframe(R["areas"], hide_index=True, width="stretch", column_config={
        "flat_type": "Flat type",
        "p5_sqm": st.column_config.NumberColumn("5th pct sqm", format="%.0f"),
        "median_sqm": st.column_config.NumberColumn("Median sqm", format="%.0f"),
        "p95_sqm": st.column_config.NumberColumn("95th pct sqm", format="%.0f")})

# ================================================================ limitations

with tabs[4]:
    st.markdown(
        """
        ### When estimates are less reliable
        **Very new flats.** The training data has no flats with a lease start after 2021.
        Tree-based models cannot extend a pattern beyond what they have seen: for a 2022 flat,
        the model treats "lease start year" like the newest flats it knows. New Bedok flats
        (lease start 2022) sold in 2026 were typically estimated about 16% too low, and more
        than a third were over 20% too low.

        **Rare or unusual flats.** Terrace, multi-generation, 1-room and some special flat
        models have only a few sales each year. With few examples, the model cannot learn their
        prices well, and their errors are larger.

        **Changing market conditions.** The model learns price levels from past sales plus the
        sale date and the previous quarter's price index. When the market turns quickly, the
        model reacts late: in fast-rising years (2021, 2022, 2024) it estimated too low.

        **Not an official valuation.** An estimate is a statistical summary of similar past
        sales. It does not inspect the flat, its condition, renovation, view, facing, exact
        location within the town or nearby amenities, which a professional valuation considers.
        HDB's official valuation process is separate and may differ.

        ### About the explanations themselves
        - SHAP explains **the model**, not the housing market. It shows what the model relies
          on, not what causes prices.
        - Effects are measured against a **baseline** (a reference sample of 100 sales from
          2017–2025). A different reference gives somewhat different numbers; the check below
          shows how much.
        - Inputs that overlap (e.g. lease start year and remaining lease) can **share credit**
          in ways that are not unique.
        """)
    stab = S["checks"]["background_stability"]
    note(f"<b>Stability check:</b> with a different, larger reference sample (300 sales), effects "
         f"changed by {stab['mean_abs_diff_pct_points']:.2f} percentage points on average, "
         f"and the most important input stayed the same for "
         f"{stab['same_top_input_share'] * 100:.0f}% of flats.")

# ================================================================ how it works

with tabs[5]:
    bm, ck = S["benchmark"], S["checks"]
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Combinations checked", f"{bm['combinations']}",
        f"2^{bm['inputs']} on/off mixes of {bm['inputs']} inputs")
    kpi(c2, "Model calls per flat", f"{bm['model_evaluations_per_row']:,}",
        f"× {bm['background_size']} reference flats")
    kpi(c3, "Time per flat", f"{bm['seconds_per_row']:.2f} s",
        "last report run; ~0.4 s when the PC is idle; cached")
    kpi(c4, "Largest add-up error", f"{ck['max_additivity_error_log']:.1e}",
        "log scale, over 300 flats")
    st.markdown(
        """
        ### Custom exact SHAP
        The standard `shap` library could not be loaded on this computer (Windows Smart App
        Control blocks one of its dependencies), so SHAP values are calculated directly by
        `hdb.explain.ExactShapley`:

        1. Take the flat to explain and a **reference sample** of 100 past sales.
        2. For every combination of the inputs (**256** for the 8 inputs), mix the flat's values
           (for inputs in the combination) with each reference flat's values (for the rest),
           and average the model's estimates.
        3. Each input's SHAP value is the weighted average change when that input is switched
           to the flat's value, over all combinations (the Shapley formula).
        4. **Check:** baseline + all SHAP values = model estimate, exactly.

        The model predicts the **logarithm** of the price, so SHAP values add up on that scale.
        Each value is shown as a % effect (exp(value) − 1). Dollar steps apply these effects
        one after another, largest first, so they add up exactly to the estimate.

        **Verified** against hand-calculated answers and a brute-force calculation over every
        possible ordering of inputs (tests in `tests/test_explain.py`).
        """)
