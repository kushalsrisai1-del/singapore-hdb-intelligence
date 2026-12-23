"""Model evaluation page (built in Milestone 4).

Run from the project root after `python -m hdb.train`:
    streamlit run app/ml_app.py --server.port 8502

Model evaluation page of the public app (also runnable on its own).
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from hdb import config
from hdb import evaluate as E
from hdb import model_results as M
from hdb.models import MODEL_LABELS as STUDY_LABELS  # Milestone 4 names (Experiments tab)

st.set_page_config(page_title="HDB Intelligence · Model evaluation", page_icon="📈",
                   layout="wide")

ML = config.REPORTS_DIR / "ml"
TEAL, AMBER, SLATE, RED = "#0f766e", "#b45309", "#64748b", "#dc2626"
MODEL_COLORS = {"baseline": "#94a3b8", "linear_regression": "#f59e0b",
                "random_forest": "#5eead4", M.EARLIER: "#2a9d8f", M.CURRENT: "#134e4a"}
MODEL_ORDER = ["baseline", "linear_regression", "random_forest", M.EARLIER, M.CURRENT]
MODEL_LABELS = {**STUDY_LABELS, M.EARLIER: "Gradient Boosting, 9 inputs (earlier version)",
                M.CURRENT: "Gradient Boosting, 8 inputs (current)"}
SGD = {"tickprefix": "$", "tickformat": ",.0f"}
SHORT = {"baseline": "Baseline", "linear_regression": "Linear", "random_forest": "Random<br>Forest",
         M.EARLIER: "Boosting<br>9 inputs", M.CURRENT: "Boosting<br>8 inputs<br>(current)"}
SPLIT_LABELS = {"validation_2025": "Validation · 2025 (models trained 2017–2024)",
                "test_2026_jan_nov": "Test · 2026 Jan–Nov (models trained 2017–2025)"}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1320px;}
    h1 {font-size: 1.9rem !important; font-weight: 700 !important; margin-bottom: 0 !important;}
    h3 {font-size: 1.15rem !important; font-weight: 650 !important; margin-top: 1.4rem !important;}
    .subtitle {color: #475569; font-size: 0.95rem; margin: 0.2rem 0 0.9rem 0;}
    .badge {display: inline-block; background: #fef3c7; color: #92400e; font-size: 0.72rem;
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
    .stTabs [data-baseweb="tab-list"] {gap: 2px; border-bottom: 1px solid #e2e8f0;}
    .stTabs [data-baseweb="tab"] {padding: 10px 16px; font-weight: 600;}
    [data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e2e8f0;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers

def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}'
                 f'</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def note(text, kind="insight"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def explain(text):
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


@st.cache_data
def load():
    needed = ["model_comparison.csv", "predictions_test_2026.parquet", "training_config.json"]
    missing = [n for n in needed if not (ML / n).exists()]
    if missing:
        return None
    saved = M.load_results()  # Milestone 4 models plus the current 8-input model
    return {
        "cmp": saved["comparison"], "bt": saved["backtest"],
        "val": saved[M.VALIDATION], "test": saved[M.TEST],
        "exp": pd.read_csv(ML / "validation_experiments.csv"),
        "cfg": json.loads((ML / "training_config.json").read_text("utf-8")),
    }


@st.cache_data(max_entries=5)
def largest(model_key: str) -> dict[str, pd.DataFrame]:
    return M.largest_errors(R["test"], model_key)


R = load()
if R is None:
    st.error("Model results not found. Run `python -m hdb.train` first.")
    st.stop()

cfg, cmp_df = R["cfg"], R["cmp"]
best = M.CURRENT
models_present = [m for m in MODEL_ORDER if m in cmp_df["model"].unique()]

with st.sidebar:
    st.markdown("### 📈 Model evaluation")
    st.caption("How accurate the models are on sales they never saw")
    split = st.radio("Evaluation data", list(SPLIT_LABELS), format_func=SPLIT_LABELS.get,
                     index=1, key="split")
    model = st.selectbox("Model for detail charts", models_present,
                         index=models_present.index(best), format_func=MODEL_LABELS.get,
                         key="model")
    st.divider()
    st.caption(f"**Used by the Price estimator:** {MODEL_LABELS[best]}. It also had the lowest "
               "2025 validation error.")
    st.caption(f"**Rows:** train {cfg['rows']['train']:,} · validation "
               f"{cfg['rows']['validation']:,} · test {cfg['rows']['test']:,}")
    st.caption("Predictions are estimates from past sales, **not** valuations or guaranteed "
               "market prices.")

pred_df = R["test"] if split == "test_2026_jan_nov" else R["val"]
pred_df = pred_df.assign(predicted=pred_df[model],
                         error=pred_df[model] - pred_df["resale_price"])
pred_df["pct_error"] = pred_df["error"] / pred_df["resale_price"] * 100

st.markdown('<h1>HDB Price Models: Evaluation <span class="badge">UNSEEN-YEAR TESTS</span></h1>',
            unsafe_allow_html=True)
st.markdown('<div class="subtitle">Five models predicting HDB resale prices, tested on sales '
            "they never saw during training.</div>", unsafe_allow_html=True)
st.markdown('<span class="chip">⚠ The 2026 test covers complete months only: Jan–Nov (December '
            'was still being registered)</span><span class="chip">⚠ Nominal SGD</span>'
            '<span class="chip">⚠ Town-level location only</span>', unsafe_allow_html=True)
st.info("The **current model** is Gradient Boosting with **8 inputs**, the one the Price "
        "estimator uses. The earlier 9-input version is kept for comparison; removing remaining "
        "lease made the model slightly more accurate. Each version was tested once on 2026 sales.")

tabs = st.tabs(["Model comparison", "Actual vs predicted", "Prediction errors", "By town",
                "By flat type", "Across years", "Experiments", "How it works"])

# ================================================================ comparison

with tabs[0]:
    sub = cmp_df[cmp_df["split"] == split].set_index("model").loc[models_present]
    b = sub.loc["baseline"]
    top = sub.loc[best]
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Current model · MAE", money(top["mae"]),
        f"{(1 - top['mae'] / b['mae']) * 100:.0f}% lower than baseline ({money(b['mae'])})")
    kpi(c2, "RMSE", money(top["rmse"]), f"baseline {money(b['rmse'])}")
    kpi(c3, "R²", f"{top['r2']:.3f}", f"baseline {b['r2']:.3f}")
    kpi(c4, "Within ±10%", f"{top['within_10pct']:.0f}%",
        f"median error {top['median_ape_pct']:.1f}% of price")
    st.caption(f"{MODEL_LABELS[best]} · {SPLIT_LABELS[split]}.")

    st.markdown("### All models")
    long = sub.reset_index().melt(id_vars="model", value_vars=["mae", "rmse"],
                                  var_name="metric", value_name="value")
    long["metric"] = long["metric"].str.upper()
    long["model_label"] = long["model"].map(SHORT)
    a, bcol = st.columns([1.4, 1])
    with a:
        fig = px.bar(long, x="model_label", y="value", color="metric", barmode="group",
                     color_discrete_map={"MAE": TEAL, "RMSE": AMBER},
                     labels={"model_label": "", "value": "Error (SGD)"})
        fig.update_yaxes(**SGD)
        show(fig, 380, title="Average error (lower is better)")
    with bcol:
        r2 = sub.reset_index().assign(model_label=lambda d: d["model"].map(SHORT))
        fig = px.bar(r2, x="model_label", y="r2", color="model", text_auto=".3f",
                     color_discrete_map=MODEL_COLORS, labels={"model_label": "", "r2": "R²"})
        fig.update_yaxes(range=[0, 1])
        show(fig, 380, legend=False, title="R² (higher is better)")
    explain("<b>MAE</b>: average size of a prediction error in dollars. <b>RMSE</b>: similar, "
            "but big misses count extra, so RMSE > MAE when some errors are large. <b>R²</b>: "
            "share of price differences the model explains (1 = all, 0 = none).")
    table = sub.reset_index()[["model", "mae", "rmse", "r2", "median_ape_pct", "within_10pct",
                               "mean_error", "setup"]]
    table["model"] = table["model"].map(MODEL_LABELS)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "model": "Model", "mae": st.column_config.NumberColumn("MAE", format="$%,.0f"),
        "rmse": st.column_config.NumberColumn("RMSE", format="$%,.0f"),
        "r2": st.column_config.NumberColumn("R²", format="%.3f"),
        "median_ape_pct": st.column_config.NumberColumn("Median error %", format="%.1f%%"),
        "within_10pct": st.column_config.NumberColumn("Within ±10%", format="%.0f%%"),
        "mean_error": st.column_config.NumberColumn("Average bias", format="$%,.0f",
                                                    help="> 0: predicts too high on average"),
        "setup": st.column_config.TextColumn("Chosen setup", width="large")})
    explain("<b>Average bias</b> shows whether a model tends to predict too high (+) or too low "
            "(−). <b>Chosen setup</b> is the input and price-index option that scored best on "
            "2025 validation for that model.")

# ================================================================ actual vs predicted

with tabs[1]:
    sample = pred_df.sample(min(len(pred_df), 8000), random_state=3)
    lo, hi = float(sample["resale_price"].min()), float(sample["resale_price"].max())
    fig = px.scatter(sample, x="resale_price", y="predicted", color="flat_type", opacity=0.45,
                     hover_data={"town": True, "flat_model": True, "floor_area_sqm": True,
                                 "storey_range": True},
                     labels={"resale_price": "Actual price (SGD)",
                             "predicted": "Predicted price (SGD)", "flat_type": "Flat type"})
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                             line=dict(color=RED, dash="dash")))
    fig.update_traces(marker=dict(size=4), selector=dict(mode="markers"))
    fig.update_xaxes(**SGD)
    fig.update_yaxes(**SGD)
    show(fig, 560, title=f"{MODEL_LABELS[model]} · {SPLIT_LABELS[split]}")
    explain("Each dot is one sale (random sample of up to 8,000). Dots on the red line were "
            "predicted exactly. Dots above it were over-predicted, dots below under-predicted. "
            "The spread widens for expensive flats, where there are fewer similar sales to "
            "learn from.")

# ================================================================ errors

with tabs[2]:
    a, b = st.columns(2)
    with a:
        clipped = pred_df["pct_error"].clip(-40, 40)
        fig = px.histogram(clipped, nbins=80, color_discrete_sequence=[TEAL],
                           labels={"value": "Prediction error (% of actual price)"})
        fig.add_vline(x=0, line_color=RED, line_dash="dash")
        show(fig, 380, legend=False, title="Distribution of errors")
        explain("Most predictions sit close to 0%. Values beyond ±40% are grouped at the edges. "
                "A peak right of 0 would mean the model tends to over-predict.")
    with b:
        s = pred_df.sample(min(len(pred_df), 8000), random_state=4)
        fig = px.scatter(s, x="predicted", y="pct_error", opacity=0.35,
                         color_discrete_sequence=[SLATE],
                         labels={"predicted": "Predicted price (SGD)",
                                 "pct_error": "Error (% of actual)"})
        fig.add_hline(y=0, line_color=RED, line_dash="dash")
        fig.update_xaxes(**SGD)
        fig.update_traces(marker=dict(size=4))
        show(fig, 380, legend=False, title="Residuals vs predicted price")
        explain("A <b>residual</b> is the error for one sale. A good model has residuals "
                "scattered evenly around 0 at every price level, with no pattern.")

    st.markdown("### Error by month")
    pm = pred_df.assign(m=pred_df["month"].dt.strftime("%Y-%m")).groupby("m").agg(
        mae=("error", lambda e: e.abs().mean()), bias=("error", "mean"),
        sales=("error", "size")).reset_index()
    fig = go.Figure()
    fig.add_bar(x=pm["m"], y=pm["mae"], name="MAE", marker_color=TEAL)
    fig.add_scatter(x=pm["m"], y=pm["bias"], name="Average bias", mode="lines+markers",
                    line=dict(color=AMBER))
    fig.update_yaxes(**SGD)
    show(fig, 340, title="Monthly error")
    explain("If the market moves after training ends, errors and bias grow month by month. "
            "This is called <b>drift</b>. Watch whether the bias line moves away from 0.")

    st.markdown("### Largest errors (2026 test)")
    st.caption(f"{MODEL_LABELS[model]} · complete months only, Jan–Nov 2026")
    worst = largest(model)
    a, b = st.columns(2)
    with a:
        sm = worst["share_flat_model"].reset_index(names="flat_model").head(8)
        fig = px.bar(sm, x="flat_model", y=["share_of_large_errors_pct", "share_of_all_rows_pct"],
                     barmode="group", color_discrete_sequence=[RED, "#cbd5e1"],
                     labels={"value": "% of rows", "flat_model": "", "variable": ""})
        fig.for_each_trace(lambda t: t.update(name={"share_of_large_errors_pct":
                                                    "Errors > 20%",
                                                    "share_of_all_rows_pct": "All sales"}[t.name]))
        show(fig, 360, title="Flat models: share of large errors vs all sales")
    with b:
        stown = worst["share_town"].reset_index(names="town").head(8)
        fig = px.bar(stown, x="town", y=["share_of_large_errors_pct", "share_of_all_rows_pct"],
                     barmode="group", color_discrete_sequence=[RED, "#cbd5e1"],
                     labels={"value": "% of rows", "town": "", "variable": ""})
        fig.for_each_trace(lambda t: t.update(name={"share_of_large_errors_pct":
                                                    "Errors > 20%",
                                                    "share_of_all_rows_pct": "All sales"}[t.name]))
        show(fig, 360, title="Towns: share of large errors vs all sales")
    explain("A red bar much taller than the grey bar means that group is <b>over-represented</b> "
            "among large errors: the model struggles there.")
    big = worst["large"]
    st.caption(f"{len(big):,} test sales ({len(big) / cfg['rows']['test'] * 100:.1f}%) were "
               "off by more than 20%. The 15 largest:")
    st.dataframe(big.head(15)[["month", "town", "flat_type", "flat_model", "floor_area_sqm",
                               "storey_range", "remaining_lease_years", "resale_price",
                               "predicted_price", "pct_error"]],
                 hide_index=True, width="stretch", column_config={
                     "resale_price": st.column_config.NumberColumn("Actual", format="$%,.0f"),
                     "predicted_price": st.column_config.NumberColumn("Predicted",
                                                                      format="$%,.0f"),
                     "pct_error": st.column_config.NumberColumn("Error %", format="%+.0f%%"),
                     "remaining_lease_years": st.column_config.NumberColumn("Lease left",
                                                                            format="%.0f")})

# ================================================================ by group

@st.cache_data
def group_metrics(split_key: str, group_type: str) -> pd.DataFrame:
    """Metrics per group for every model, on the selected evaluation data."""
    preds = R["test"] if split_key == "test_2026_jan_nov" else R["val"]
    frames = []
    for m in models_present:
        d = preds.rename(columns={m: "predicted_price"})
        frames.append(E.grouped_metrics(d, group_type).rename(columns={group_type: "group"})
                      .assign(model=m))
    return pd.concat(frames, ignore_index=True)


def group_tab(group_type: str, label: str) -> None:
    g = group_metrics(split, group_type)
    mine = g[g["model"] == model]
    st.caption(f"{SPLIT_LABELS[split]}. Groups with fewer than 30 sales are faded.")
    metric = st.segmented_control("Measure", ["MAE (SGD)", "Median error %"], default="MAE (SGD)",
                                  key=f"m_{group_type}") or "MAE (SGD)"
    col = "mae" if metric == "MAE (SGD)" else "median_ape_pct"
    mine = mine.sort_values(col)
    fig = px.bar(mine, x=col, y="group", orientation="h", color_discrete_sequence=[TEAL],
                 hover_data={"rows": ":,", "r2": ":.3f", "median_ape_pct": ":.1f"},
                 labels={col: metric, "group": "", "rows": "Sales"})
    fig.update_traces(marker_opacity=[0.4 if r < 30 else 1 for r in mine["rows"]])
    if col == "mae":
        fig.update_xaxes(**SGD)
    else:
        fig.update_xaxes(ticksuffix="%")
    show(fig, max(320, 22 * len(mine) + 80), legend=False,
         title=f"{MODEL_LABELS[model]}: error by {label}")
    explain("MAE in dollars is naturally higher where flats are more expensive. "
            "<b>Median error %</b> compares groups fairly regardless of price level.")
    comp = g.pivot_table(index="group", columns="model", values=col).reindex(
        columns=models_present)
    comp = comp.rename(columns=MODEL_LABELS)
    st.dataframe(comp.style.format("${:,.0f}" if col == "mae" else "{:.1f}%"),
                 width="stretch")
    explain(f"All models side by side, per {label}.")


with tabs[3]:
    group_tab("town", "town")
with tabs[4]:
    group_tab("flat_type", "flat type")

# ================================================================ across years

with tabs[5]:
    bt = R["bt"].copy()
    bt["order"] = bt["model"].map(MODEL_ORDER[::-1].index)  # current model first
    bt = bt.sort_values(["order", "test_year"])
    bt["model_label"] = bt["model"].map(MODEL_LABELS)
    bt["short"] = bt["model"].map(SHORT).str.replace("<br>", " ")  # long names hide the title
    line_colors = {SHORT[k].replace("<br>", " "): v for k, v in MODEL_COLORS.items()}
    a, b = st.columns(2)
    with a:
        fig = px.line(bt, x="test_year", y="mae", color="short", markers=True,
                      color_discrete_map=line_colors,
                      labels={"test_year": "Year predicted", "mae": "MAE (SGD)",
                              "short": ""})
        fig.update_yaxes(**SGD)
        show(fig, 380, title="MAE by year")
    with b:
        fig = px.line(bt, x="test_year", y="median_ape_pct", color="short", markers=True,
                      color_discrete_map=line_colors,
                      labels={"test_year": "Year predicted", "median_ape_pct": "Median error %",
                              "short": ""})
        fig.update_yaxes(ticksuffix="%")
        show(fig, 380, title="Median % error by year")
    explain("<b>Backtest:</b> for each year, the model is trained only on earlier years and then "
            "predicts that year, as if we had been using it in real time. 2026 covers complete "
            "months only (Jan–Nov). "
            "Years when prices moved fast (2021–2024) are harder because the future market "
            "level differs from the past.")
    st.dataframe(bt[["test_year", "model_label", "train_years", "rows", "mae", "rmse", "r2",
                     "median_ape_pct", "mean_error"]], hide_index=True, width="stretch",
                 column_config={
                     "mae": st.column_config.NumberColumn("MAE", format="$%,.0f"),
                     "rmse": st.column_config.NumberColumn("RMSE", format="$%,.0f"),
                     "r2": st.column_config.NumberColumn("R²", format="%.3f"),
                     "median_ape_pct": st.column_config.NumberColumn("Median %",
                                                                     format="%.1f%%"),
                     "mean_error": st.column_config.NumberColumn("Bias", format="$%,.0f")})

# ================================================================ experiments

with tabs[6]:
    exp = R["exp"]
    note("<b>Earlier study (Milestone 4, 9 inputs).</b> These experiments chose the inputs and "
         "settings of the 9-input model. The later test that led to the current 8-input model is "
         "in docs/experiment_remaining_lease.md.")
    st.markdown("### Which inputs help? (Gradient Boosting, validation 2025)")
    fe = exp[exp["experiment"] == "features"].copy()
    fig = px.bar(fe, x="mae", y="setup", orientation="h", color_discrete_sequence=[TEAL],
                 labels={"mae": "Validation MAE (SGD)", "setup": ""})
    fig.update_xaxes(**SGD)
    fig.update_yaxes(categoryorder="array", categoryarray=fe["setup"].tolist()[::-1])
    show(fig, 520, legend=False)
    explain("Top rows add inputs one at a time. 'All except …' rows remove one input from the "
            "full set: if MAE rises a lot, that input matters. Lower MAE is better.")

    st.markdown("### Does the lagged price index help?")
    pi = exp[exp["experiment"] == "price_index"].copy()
    pi["model_label"] = pi["model"].map(STUDY_LABELS)
    fig = px.bar(pi, x="setup", y="mae", color="model_label", barmode="group",
                 color_discrete_map={STUDY_LABELS[k]: MODEL_COLORS[k] for k in STUDY_LABELS},
                 labels={"setup": "", "mae": "Validation MAE (SGD)", "model_label": ""})
    fig.update_yaxes(**SGD)
    show(fig, 420)
    explain("The index is only used with a delay (previous quarter, or two quarters back), "
            "because the current quarter's index is published after the quarter ends. "
            "<b>Index-adjusted target</b> means the model learns price relative to the market "
            "level, then scales back up with the latest published index.")
    st.dataframe(exp[["experiment", "model", "setup", "mae", "rmse", "r2", "mean_error",
                      "fit_seconds"]], hide_index=True, width="stretch", column_config={
        "mae": st.column_config.NumberColumn("MAE", format="$%,.0f"),
        "rmse": st.column_config.NumberColumn("RMSE", format="$%,.0f"),
        "r2": st.column_config.NumberColumn("R²", format="%.4f"),
        "mean_error": st.column_config.NumberColumn("Bias", format="$%,.0f")})

# ================================================================ how it works

with tabs[7]:
    a, b = st.columns(2)
    with a:
        st.markdown(
            """
            ### How the models were built
            - **Training data:** 2017–2024 sales. **Validation:** 2025, used to choose inputs,
              settings and the best model. **Test:** Jan–Nov 2026 (complete months only), used
              once for each version.
            - **Time-based split:** we always predict the future from the past, like real use.
              A random split would let the model "peek" at future prices.
            - **Final models** are retrained on 2017–2025 before the 2026 test.
            - **Target:** the model learns the logarithm of price, so errors act like
              percentages, then converts back to dollars.
            - **Models:** baseline (median of same town and flat type, last 12 months),
              Linear Regression, Random Forest, Gradient Boosting. The current version of
              Gradient Boosting leaves out remaining lease, which repeats the lease start year
              and sale date.
            """)
    with b:
        st.markdown(
            """
            ### Preventing data leakage
            **Leakage** = the model uses information it would not have when predicting.
            - Encoders and baseline medians learn from training data only.
            - No inputs calculated from the price (e.g. price per sqm).
            - Price index only from **earlier** quarters (already published).
            - The partial month (Dec 2026) is excluded.

            ### Limitations
            - Town-level location only: no exact address, MRT distance or amenities.
            - No flat condition or renovation information.
            - Rare flat types (terrace, multi-generation, 1-room) have few examples.
            - **Very new flats** may get less accurate predictions. The training data has no
              flats with a lease start after 2021, so the model has never seen newer ones.
              Example: new Bedok flats (lease start 2022) sold in 2026 were typically
              estimated about 16% too low, and more than a third were over 20% too low.
            - The price index is used from the previous quarter. In the first ~3 weeks of a
              quarter HDB has only published a flash estimate of it; the data holds final
              figures.
            - Prices shift with the market; errors grow if the market changes quickly.
            - Predictions are **estimates**, not valuations.
            """)
