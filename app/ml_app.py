"""How accurate is it? (built in Milestone 4).

Run from the project root after `python -m hdb.train`:
    streamlit run app/ml_app.py --server.port 8502

Page of the public app (also runnable on its own).
"""

from __future__ import annotations

import json

import notices
import page_ui as ui
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import theme
import words

from hdb import config
from hdb import evaluate as E
from hdb import model_results as M
from hdb.estimator import display_name

st.set_page_config(page_title="HDB Intelligence · How accurate is it?", page_icon="📈",
                   layout="wide")

ML = config.REPORTS_DIR / "ml"
TEAL, AMBER, SLATE, RED = (theme.c(k) for k in ("accent", "second", "neutral", "bad"))
MODEL_COLORS = {"baseline": SLATE, "linear_regression": AMBER,
                "random_forest": theme.c("flats")[2], M.EARLIER: theme.c("good"), M.CURRENT: TEAL}
MODEL_ORDER = ["baseline", "linear_regression", "random_forest", M.EARLIER, M.CURRENT]
MODEL_LABELS = {"baseline": "Simple guess", "linear_regression": "Straight-line method",
                "random_forest": "Many-decision-trees method", M.EARLIER: "Our earlier version",
                M.CURRENT: "Our estimator"}
SGD = {"tickprefix": "$", "tickformat": ",.0f"}
SHORT = {"baseline": "Simple<br>guess", "linear_regression": "Straight<br>line",
         "random_forest": "Many<br>trees", M.EARLIER: "Our earlier<br>version",
         M.CURRENT: "Our<br>estimator"}
SPLIT_LABELS = {"validation_2025": "2025 check, used to choose the best version",
                "test_2026_jan_nov": "Final check on 2026 sales it had never seen"}
MISSES = {"mae": "Average miss", "rmse": "Average miss, big misses counting more"}
DOLLARS = "Singapore dollars"
IN_PERCENT, IN_DOLLARS = "Typical miss in percent", "Average miss in dollars"
SETUPS = {  # plain names of the saved test versions
    "core: town, flat type, area, storey, lease left":
        "Town, flat type, size, floor level, years left",
    "+ flat model": "+ flat design",
    "+ lease start year": "+ year the lease began",
    "+ time index (month number)": "+ sale date",
    "+ lagged price index as input": "+ HDB price index",
    "time index set, exact duplicates removed": "With sale date, identical records removed",
    "no index (time index only)": "No index, only the sale date",
    "index lag 1 as input": "Index from last quarter as a detail",
    "index-adjusted target, lag 1": "Prices adjusted by last quarter's index",
    "index-adjusted target, lag 2": "Prices adjusted by the index from two quarters back",
    "index-adjusted target lag 1 + time index":
        "Prices adjusted by last quarter's index, plus sale date",
}


def plain_setup(name: str) -> str:
    if name.startswith("all except "):
        detail = words.DETAILS[name.removeprefix("all except ")]
        return "Everything except " + (detail if detail.startswith("HDB") else
                                       detail[0].lower() + detail[1:])
    if name.startswith("tuning "):  # e.g. tuning {"max_iter": 800}
        return "Settings: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in
                                        json.loads(name.removeprefix("tuning ")).items())
    return SETUPS.get(name, name)


# ---------------------------------------------------------------- helpers

show = theme.show
money = ui.money
number = st.column_config.NumberColumn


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
    st.error("The saved results are missing. Run `python -m hdb.train` first.")
    notices.stop_page()

cfg, cmp_df = R["cfg"], R["cmp"]
best = M.CURRENT
models_present = [m for m in MODEL_ORDER if m in cmp_df["model"].unique()]

HEAD = ui.header("How accurate is it?", "See how close our estimates came to real sale prices",
                 "how",
                 has_figure=True)
RAIL, BOARD = ui.side_by_side()
with ui.filters(RAIL, "Choose a check and a method"):
    split = st.radio("Which check?", list(SPLIT_LABELS), format_func=SPLIT_LABELS.get,
                     index=1, key="split")
    model = st.selectbox("Which method?", models_present,
                         index=models_present.index(best), format_func=MODEL_LABELS.get,
                         key="model")
ui.side_note(RAIL, "We hid some sales from the estimator, asked it for their prices, then compared "
             "its answers with the real prices. The final check uses January to November 2026, "
             "because December was still being recorded.",
             f"**Sales used:** learned from {cfg['rows']['train']:,}, checked on "
             f"{cfg['rows']['validation']:,} from 2025, then on {cfg['rows']['test']:,} from 2026. "
             "Estimates come from past sales. They are **not** valuations or guaranteed prices.")

pred_df = R["test"] if split == "test_2026_jan_nov" else R["val"]
pred_df = pred_df.assign(predicted=pred_df[model],
                         error=pred_df[model] - pred_df["resale_price"])
pred_df["pct_error"] = pred_df["error"] / pred_df["resale_price"] * 100
chosen = MODEL_LABELS[model]

headline = cmp_df[(cmp_df["split"] == split) & (cmp_df["model"] == best)].iloc[0]
ui.figure(HEAD, "Within 10% of the real price", f"{headline['within_10pct']:.0f}%",
          f"half were within {headline['median_ape_pct']:.1f}%")


def compare_methods() -> None:
    sub = cmp_df[cmp_df["split"] == split].set_index("model").loc[models_present]
    b = sub.loc["baseline"]
    top = sub.loc[best]
    ui.facts([
        ("Close to the real price", f"{top['within_10pct']:.0f}%",
         f"of estimates were within 10%. Half were within {top['median_ape_pct']:.1f}%."),
        (words.MAE, money(top["mae"]),
         f"{words.MAE_MEANING}. A simple guess: {money(b['mae'])}."),
        (words.RMSE, money(top["rmse"]),
         f"{words.RMSE_MEANING}. A simple guess: {money(b['rmse'])}."),
        (words.R2, f"{top['r2']:.3f}",
         f"{words.R2_MEANING}. A simple guess: {b['r2']:.3f}."),
    ])
    st.caption(f"{MODEL_LABELS[best]}. {SPLIT_LABELS[split]}.")

    a, bcol = st.columns([1.4, 1])
    with a:
        st.markdown("### Which method misses by the least?")
        least = sub["mae"].idxmin()
        ui.takeaway(f"{MODEL_LABELS[least]} had the smallest average miss: "
                    f"{money(sub.loc[least, 'mae'])}. Lower is better.")
        long = sub.reset_index().melt(id_vars="model", value_vars=["mae", "rmse"],
                                      var_name="metric", value_name="value")
        long["metric"] = long["metric"].map(MISSES)
        long["model_label"] = long["model"].map(SHORT)
        fig = px.bar(long, x="model_label", y="value", color="metric", barmode="group",
                     color_discrete_map={MISSES["mae"]: TEAL, MISSES["rmse"]: AMBER},
                     labels={"model_label": "Method", "value": f"Miss ({DOLLARS})",
                             "metric": ""})
        fig.update_yaxes(**SGD)
        show(fig, 400)
    with bcol:
        st.markdown("### Which method follows real prices best?")
        closest = sub["r2"].idxmax()
        ui.takeaway(f"{MODEL_LABELS[closest]} came closest: {sub.loc[closest, 'r2']:.3f} out of "
                    "1. Higher is better.")
        r2 = sub.reset_index().assign(model_label=lambda d: d["model"].map(SHORT))
        fig = px.bar(r2, x="model_label", y="r2", color="model_label", text_auto=".3f",
                     color_discrete_map={SHORT[k]: v for k, v in MODEL_COLORS.items()},
                     labels={"model_label": "Method", "r2": "Closeness (1 is perfect)"})
        fig.update_yaxes(range=[0, 1])
        show(fig, 400, legend=False)
    with st.expander("What are these methods?"):
        ui.explain("<b>Our estimator</b> uses 8 details of a flat. It builds many small decision "
                   "trees, each one correcting the last.<br><b>Our earlier version</b> also used "
                   "the years left on the lease. Leaving that out made it slightly more accurate."
                   "<br><b>Many-decision-trees method</b> averages the answers of many separate "
                   "decision trees.<br><b>Straight-line method</b> adds or takes away a fixed "
                   "percentage for each detail.<br><b>Simple guess</b> is the recent median price "
                   "for the same town and flat type.")
    st.markdown("### All the numbers")
    table = sub.reset_index()[["model", "mae", "rmse", "r2", "median_ape_pct", "within_10pct",
                               "mean_error"]]
    table["model"] = table["model"].map(MODEL_LABELS)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "model": "Method", "mae": number(MISSES["mae"], format="$%,.0f"),
        "rmse": number(MISSES["rmse"], format="$%,.0f"),
        "r2": number("Closeness (1 is perfect)", format="%.3f"),
        "median_ape_pct": number("Half were within", format="%.1f%%"),
        "within_10pct": number("Within 10% of the real price", format="%.0f%%"),
        "mean_error": number("Too high (+) or too low (−)", format="$%,.0f",
                             help="The average of all misses. Above 0 means the estimates were "
                                  "usually too high.")})


def estimate_and_price() -> None:
    st.markdown("### How close were the estimates to real prices?")
    near = (pred_df["pct_error"].abs() <= 10).mean() * 100
    ui.takeaway(f"{chosen}: {near:.0f}% of estimates were within 10% of the real price.")
    sample = pred_df.sample(min(len(pred_df), 8000), random_state=3)
    lo, hi = float(sample["resale_price"].min()), float(sample["resale_price"].max())
    fig = px.scatter(sample, x="resale_price", y="predicted", color="flat_type", opacity=0.45,
                     hover_data={"town": True, "flat_model": True, "floor_area_sqm": True,
                                 "storey_range": True},
                     labels={"resale_price": f"Real price ({DOLLARS})",
                             "predicted": f"Our estimate ({DOLLARS})", "flat_type": "Flat type",
                             "town": "Town", "flat_model": "Flat design",
                             "floor_area_sqm": "Square metres", "storey_range": "Floors"})
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Exactly right",
                             line=dict(color=RED, dash="dash")))
    fig.update_traces(marker=dict(size=4), selector=dict(mode="markers"))
    fig.update_xaxes(**SGD)
    fig.update_yaxes(**SGD)
    show(fig, 560)
    ui.explain("Each dot is one sale (up to 8,000 picked at random). On the red line, the estimate "
               "was exactly right. Above it, the estimate was too high. Below it, too low. "
               "Expensive flats are harder, because there are fewer similar sales to learn from.")


def how_far_off() -> None:
    a, b = st.columns(2)
    with a:
        st.markdown("### How far off were the estimates?")
        ui.takeaway(f"Half of them were within {pred_df['pct_error'].abs().median():.1f}% of the "
                    "real price.")
        fig = px.histogram(pred_df["pct_error"].clip(-40, 40), nbins=80,
                           color_discrete_sequence=[TEAL])
        fig.add_vline(x=0, line_color=RED, line_dash="dash")
        fig.update_xaxes(title="Miss (% of the real price)", ticksuffix="%")
        fig.update_yaxes(title="Number of sales")
        show(fig, 380, legend=False)
        ui.explain("Left of the red line, the estimate was too low. Right of it, too high. Misses "
                   "of more than 40% are grouped at the ends.")
    with b:
        st.markdown("### Is it worse for expensive flats?")
        middle = pred_df["predicted"].median()
        cheap = pred_df.loc[pred_df["predicted"] <= middle, "pct_error"].abs().median()
        dear = pred_df.loc[pred_df["predicted"] > middle, "pct_error"].abs().median()
        ui.takeaway(f"Half of the estimates up to {money(middle)} were within {cheap:.1f}%. Above "
                    f"that, half were within {dear:.1f}%.")
        s = pred_df.sample(min(len(pred_df), 8000), random_state=4)
        fig = px.scatter(s, x="predicted", y="pct_error", opacity=0.35,
                         color_discrete_sequence=[SLATE],
                         labels={"predicted": f"Our estimate ({DOLLARS})",
                                 "pct_error": "Miss (% of the real price)"})
        fig.add_hline(y=0, line_color=RED, line_dash="dash")
        fig.update_xaxes(**SGD)
        fig.update_yaxes(ticksuffix="%")
        fig.update_traces(marker=dict(size=4))
        show(fig, 380, legend=False)
        ui.explain("Each dot is one sale. Dots spread evenly above and below the red line are a "
                   "good sign: the estimator does not lean one way.")

    worst = largest(model)
    st.markdown("### Does it get less accurate over time?")
    pm = pred_df.assign(m=pred_df["month"].dt.strftime("%Y-%m")).groupby("m").agg(
        mae=("error", lambda e: e.abs().mean()), bias=("error", "mean"),
        sales=("error", "size")).reset_index()
    ui.takeaway(f"The average miss was {money(pm['mae'].iloc[0])} in "
                f"{pd.Timestamp(pm['m'].iloc[0]):%B %Y} and "
                f"{money(pm['mae'].iloc[-1])} in "
                f"{pd.Timestamp(pm['m'].iloc[-1]):%B %Y}.")
    fig = go.Figure()
    fig.add_bar(x=pm["m"], y=pm["mae"], name="Average miss", marker_color=TEAL)
    fig.add_scatter(x=pm["m"], y=pm["bias"], name="Too high (+) or too low (−)",
                    mode="lines+markers", line=dict(color=AMBER))
    fig.update_yaxes(title=DOLLARS, **SGD)
    fig.update_xaxes(title="Month of sale")
    show(fig, 360)
    ui.explain("If prices move after the estimator has finished learning, it can become less "
               "accurate. Watch whether the line moves away from 0.")

    st.markdown("### Where were the biggest misses?")
    st.caption(f"{chosen}. Final check on 2026 sales, January to November. A big miss means more "
               "than 20% off.")
    a, b = st.columns(2)
    for col, key, name in ((a, "share_flat_model", "Flat design"), (b, "share_town", "Town")):
        with col:
            shares = worst[key].reset_index(names="group").head(8)
            st.markdown(f"**By {name.lower()}**")
            if len(shares):
                gap = shares["share_of_large_errors_pct"] - shares["share_of_all_rows_pct"]
                row = shares.loc[gap.idxmax()]
                ui.takeaway(f"{display_name(row['group'])} flats were "
                            f"{row['share_of_large_errors_pct']:.0f}% of the big misses but only "
                            f"{row['share_of_all_rows_pct']:.0f}% of all sales.")
            fig = px.bar(shares.rename(columns={"share_of_large_errors_pct": "Big misses",
                                                "share_of_all_rows_pct": "All sales"}),
                         x="group", y=["Big misses", "All sales"], barmode="group",
                         color_discrete_sequence=[RED, SLATE],
                         labels={"value": "Share (%)", "group": name, "variable": ""})
            show(fig, 380)
    ui.explain("Where the red bar is much taller than the grey one, the estimator finds those "
               "flats harder.")

    st.markdown("### The 15 biggest misses")
    big = worst["large"]
    st.caption(f"{len(big):,} of the 2026 sales ({len(big) / cfg['rows']['test'] * 100:.1f}%) "
               "were "
               "a big miss.")
    st.dataframe(big.head(15)[["month", "town", "flat_type", "flat_model", "floor_area_sqm",
                               "storey_range", "remaining_lease_years", "resale_price",
                               "predicted_price", "pct_error"]],
                 hide_index=True, width="stretch", column_config={
                     "month": st.column_config.DateColumn("Month", format="MMM YYYY"),
                     "town": "Town", "flat_type": "Flat type", "flat_model": "Flat design",
                     "floor_area_sqm": number("Square metres", format="%.0f"),
                     "storey_range": "Floors",
                     "resale_price": number("Real price", format="$%,.0f"),
                     "predicted_price": number("Our estimate", format="$%,.0f"),
                     "pct_error": number("Miss", format="%+.0f%%"),
                     "remaining_lease_years": number("Years left on the lease", format="%.0f")})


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
    st.markdown(f"### Which {label}s are harder to estimate?")
    metric = st.segmented_control("Show", [IN_PERCENT, IN_DOLLARS], default=IN_PERCENT,
                                  key=f"m_{group_type}") or IN_PERCENT
    col = "mae" if metric == IN_DOLLARS else "median_ape_pct"
    mine = mine.sort_values(col)
    solid = mine[mine["rows"] >= 30]
    if len(solid):
        hard, easy = solid.iloc[-1], solid.iloc[0]
        shown = (lambda v: money(v)) if col == "mae" else (lambda v: f"{v:.1f}%")
        ui.takeaway(f"{display_name(hard['group'])} was the hardest ({shown(hard[col])}) and "
                    f"{display_name(easy['group'])} the easiest ({shown(easy[col])}).")
    fig = px.bar(mine, x=col, y="group", orientation="h", color_discrete_sequence=[TEAL],
                 hover_data={"rows": ":,", "median_ape_pct": ":.1f"},
                 labels={"mae": f"{IN_DOLLARS} ({DOLLARS})",
                         "median_ape_pct": "Typical miss (% of the real price)",
                         "group": label.capitalize(), "rows": "Sales"})
    fig.update_traces(marker_opacity=[0.4 if r < 30 else 1 for r in mine["rows"]])
    if col == "mae":
        fig.update_xaxes(**SGD)
    else:
        fig.update_xaxes(ticksuffix="%")
    show(fig, max(340, 22 * len(mine) + 100), legend=False)
    ui.explain(f"{chosen}. {SPLIT_LABELS[split]}. Typical miss means half of the estimates were "
               "closer than this. It is the fairer choice, because the average miss in dollars is "
               "naturally larger where flats cost more. Faded bars have fewer than 30 sales.")
    with st.expander(f"All methods, for each {label}"):
        comp = g.pivot_table(index="group", columns="model", values=col).reindex(
            columns=models_present)
        comp = comp.rename(columns=MODEL_LABELS)
        comp.index.name = label.capitalize()
        st.dataframe(comp.style.format("${:,.0f}" if col == "mae" else "{:.1f}%"),
                     width="stretch")


def by_town() -> None:
    group_tab("town", "town")


def by_flat_type() -> None:
    group_tab("flat_type", "flat type")


def year_by_year() -> None:
    bt = R["bt"].copy()
    bt["order"] = bt["model"].map(MODEL_ORDER[::-1].index)  # current model first
    bt = bt.sort_values(["order", "test_year"])
    bt["model_label"] = bt["model"].map(MODEL_LABELS)
    ours = bt[bt["model"] == best].set_index("test_year")
    line_colors = {MODEL_LABELS[k]: v for k, v in MODEL_COLORS.items()}
    a, b = st.columns(2)
    with a:
        st.markdown("### Average miss each year")
        ui.takeaway(f"Our estimator's average miss was largest in {ours['mae'].idxmax()} "
                    f"({money(ours['mae'].max())}) and smallest in {ours['mae'].idxmin()} "
                    f"({money(ours['mae'].min())}).")
        fig = px.line(bt, x="test_year", y="mae", color="model_label", markers=True,
                      color_discrete_map=line_colors,
                      labels={"test_year": "Year of the sales",
                              "mae": f"Average miss ({DOLLARS})", "model_label": ""})
        fig.update_yaxes(**SGD)
        show(fig, 400)
    with b:
        st.markdown("### Typical miss each year, in percent")
        pct = ours["median_ape_pct"]
        ui.takeaway(f"In {pct.idxmin()}, half of our estimates were within {pct.min():.1f}%. In "
                    f"{pct.idxmax()}, half were within {pct.max():.1f}%.")
        fig = px.line(bt, x="test_year", y="median_ape_pct", color="model_label", markers=True,
                      color_discrete_map=line_colors,
                      labels={"test_year": "Year of the sales",
                              "median_ape_pct": "Typical miss (% of the real price)",
                              "model_label": ""})
        fig.update_yaxes(ticksuffix="%")
        show(fig, 400)
    ui.explain("This checks the estimator on past years. For each year, it learns only from "
               "earlier years, then estimates that year's sales. 2026 covers January to November. "
               "Years when prices moved fast, such as 2021–2024, can be harder.")
    with st.expander("See the numbers"):
        st.dataframe(bt[["test_year", "model_label", "train_years", "rows", "mae", "rmse", "r2",
                         "median_ape_pct", "mean_error"]], hide_index=True, width="stretch",
                     column_config={
                         "test_year": number("Year", format="%d"), "model_label": "Method",
                         "train_years": "Learned from", "rows": number("Sales", format="%,d"),
                         "mae": number(MISSES["mae"], format="$%,.0f"),
                         "rmse": number(MISSES["rmse"], format="$%,.0f"),
                         "r2": number("Closeness (1 is perfect)", format="%.3f"),
                         "median_ape_pct": number("Half were within", format="%.1f%%"),
                         "mean_error": number("Too high (+) or too low (−)", format="$%,.0f")})


def versions_tried() -> None:
    exp = R["exp"].assign(plain=R["exp"]["setup"].map(plain_setup))
    ui.note("<b>Earlier study.</b> These tests chose the details and settings of our earlier "
            "version, which used 9 details. A later test led to the 8 details we use now.")
    st.markdown("### Which details help the most?")
    fe = exp[exp["experiment"] == "features"].copy()
    without = fe[fe["setup"].str.startswith("all except")]
    worst_without = without.loc[without["mae"].idxmax()]
    ui.takeaway(f"Leaving out {worst_without['plain'].removeprefix('Everything except ')} hurt "
                f"the most: the average miss became {money(worst_without['mae'])}.")
    fig = px.bar(fe, x="mae", y="plain", orientation="h", color_discrete_sequence=[TEAL],
                 labels={"mae": f"Average miss in the 2025 check ({DOLLARS})",
                         "plain": "Details used"})
    fig.update_xaxes(**SGD)
    fig.update_yaxes(categoryorder="array", categoryarray=fe["plain"].tolist()[::-1])
    show(fig, 520, legend=False)
    ui.explain("The top bars add one detail at a time. The 'Everything except' bars leave one "
               "out. "
               "A smaller miss is better.")

    st.markdown("### Does HDB's price index help?")
    pi = exp[exp["experiment"] == "price_index"].copy()
    pi["model_label"] = pi["model"].map(MODEL_LABELS)
    least = pi.loc[pi["mae"].idxmin()]
    ui.takeaway(f"The smallest average miss, {money(least['mae'])}, came from "
                f"{least['model_label'][0].lower() + least['model_label'][1:]} with: "
                f"{least['plain'][0].lower() + least['plain'][1:]}.")
    fig = px.bar(pi, x="plain", y="mae", color="model_label", barmode="group",
                 color_discrete_map={MODEL_LABELS[k]: MODEL_COLORS[k] for k in MODEL_COLORS},
                 labels={"plain": "How the index was used",
                         "mae": f"Average miss in the 2025 check ({DOLLARS})",
                         "model_label": ""})
    fig.update_yaxes(**SGD)
    show(fig, 460)
    ui.explain("The index tracks overall resale prices. We only use it from an earlier "
               "quarter (a "
               "three-month period), because the current one is published after the quarter "
               "ends.")
    with st.expander("See every version we tried"):
        shown = exp.assign(model=exp["model"].map(MODEL_LABELS), experiment=exp["experiment"].map(
            {"features": "Which details", "price_index": "Price index", "tuning": "Settings"}))
        st.dataframe(shown[["experiment", "model", "plain", "mae", "rmse", "r2", "mean_error"]],
                     hide_index=True, width="stretch", column_config={
                         "experiment": "What we tested", "model": "Method", "plain": "Version",
                         "mae": number(MISSES["mae"], format="$%,.0f"),
                         "rmse": number(MISSES["rmse"], format="$%,.0f"),
                         "r2": number("Closeness (1 is perfect)", format="%.4f"),
                         "mean_error": number("Too high (+) or too low (−)", format="$%,.0f")})


def how_we_tested() -> None:
    a, b = st.columns(2)
    with a:
        st.markdown(
            """
            ### How we tested
            1. The estimator **learned from sales in 2017–2024**.
            2. We used **2025 sales** to choose the best version.
            3. That version learned again from **2017–2025**.
            4. We checked each version once on **2026 sales** (January to November) it had
               never seen.

            We always estimate later sales from earlier ones, as in real life. Mixing the years
            would let the estimator peek at future prices.

            ### How we kept it fair
            The estimator must not use information from the future by accident.
            - It learns only from sales made before the ones it is checked on.
            - It never sees anything worked out from the real price.
            - It uses HDB's price index only from an earlier quarter.
            - December 2026 is left out, because it is still being recorded.
            """)
    with b:
        st.markdown(
            """
            ### What it cannot do
            - It knows the town, but not the exact address, the distance to a train station or what
              is nearby.
            - It does not know a flat's condition or renovation.
            - Rare flats (terrace, multi-generation, 1-room) have few sales to learn from.
            - **Very new flats are harder.** It has not learned from any flat with a lease that
              began after 2021. New Bedok flats (lease began 2022) sold in 2026 were typically
              estimated about 16% too low, and more than a third were over 20% too low.
            - In the first three weeks or so of a quarter, HDB has published only an early figure
              for its price index. Our data holds the final figures.
            - It is less accurate when prices change quickly.
            - Estimates are **not** valuations.
            """)
    with st.expander("Technical names"):
        ui.explain(
            f"<b>{words.MAE}</b>: {words.MAE_MEANING}.<br>"
            f"<b>{words.RMSE}</b>: {words.RMSE_MEANING}.<br>"
            f"<b>{words.R2}</b>: {words.R2_MEANING}. It is the share of price differences the "
            "estimates explain.<br>"
            "<b>Median absolute percentage error</b>: our 'typical miss'.<br>"
            "<b>Gradient Boosting</b>: the method behind our estimator.<br>"
            "<b>Random Forest</b>: the many-decision-trees method.<br>"
            "<b>Linear Regression</b>: the straight-line method.<br>"
            "<b>Baseline</b>: the simple guess.<br>"
            "<b>Training, validation and test data</b>: the sales it learned from, the 2025 check "
            "and the final 2026 check.<br>"
            "<b>Backtest</b>: the check on past years.<br>"
            "<b>Drift</b>: getting less accurate as prices move.<br>"
            "<b>Data leakage</b>: using information from the future by accident.<br>"
            "<b>Log target</b>: the estimator learns the logarithm of the price, so its misses "
            "behave like percentages, then turns the answer back into dollars.")


PARTS = {
    "Compare methods": compare_methods,
    "Estimate and real price": estimate_and_price,
    "How far off": how_far_off,
    "By town": by_town,
    "By flat type": by_flat_type,
    "Year by year": year_by_year,
    "Versions we tried": versions_tried,
    "How we tested": how_we_tested,
}
with BOARD:
    tabs = st.tabs(list(PARTS), key="accuracy_tab", on_change="rerun")
    for tab, draw in zip(tabs, PARTS.values(), strict=True):
        if tab.open:  # only the open part is worked out
            with tab:
                draw()
