"""How the price is worked out (built in Milestone 5).

Run from the project root after `python -m hdb.explain_report`:
    streamlit run app/xai_app.py --server.port 8503

Page of the public app (also runnable on its own).
"""

from __future__ import annotations

import json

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

from hdb import config
from hdb import explain as X
from hdb import features as F
from hdb.estimator import display_name
from hdb.selection import load_selected

st.set_page_config(page_title="HDB Intelligence · How the price is worked out", page_icon="🔍",
                   layout="wide")

XAI = config.REPORTS_DIR / "xai"
TEAL, AMBER, RED, SLATE, BLUE = (
    theme.c(k) for k in ("good", "second", "bad", "neutral", "accent"))
SGD = {"tickprefix": "$", "tickformat": ",.0f"}
NUMERIC = ["floor_area_sqm", "storey_mid", "remaining_lease_years", "lease_commence_year",
           "time_index", "rpi_lag1"]

number = st.column_config.NumberColumn
UNITS = {"floor_area_sqm": "Size (square metres)", "storey_mid": "Floor level (middle floor)",
         "rpi_lag1": "HDB price index in the quarter before"}
EXAMPLES = {
    "Older 3-room flat with a short remaining lease": "Older 3-room flat with few years left",
    "New Bedok flat (lease start 2022, beyond training data)":
        "New Bedok flat (lease began 2022, newer than any it learned from)"}
SETS = {"Selected (8 inputs)": "The version we use (8 details)",
        "Plus remaining lease (Milestone 4)": "With years left added",
        "Without lease start year": "Without the year the lease began",
        "Without flat type": "Without flat type"}


def in_sentence(name: str) -> str:
    """'Sale date' -> 'sale date', but 'HDB price index' stays."""
    return name if name.startswith("HDB") else name[0].lower() + name[1:]


show = theme.show
money = ui.money


def describe_input(feature: str, value) -> str:
    if feature == "time_index":
        y, m = divmod(int(value), 12)
        return pd.Timestamp(year=F.MODEL_START_YEAR + y, month=m + 1, day=1).strftime("%b %Y")
    if feature == "floor_area_sqm":
        return f"{value:.0f} square metres"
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


@st.cache_resource(show_spinner="Getting the estimator ready…")
def load_explainer():
    model, _meta = load_selected()  # the currently selected model, checked against metadata
    background = pd.read_parquet(XAI / "background.parquet")
    return X.ModelExplainer(model, background)


def load_test() -> pd.DataFrame:
    return shared_data.test_2026()  # shared read-only copy


@st.cache_data(show_spinner="Working out the steps…")
def explain_row(row_json: str) -> dict:
    """Exact SHAP for one flat. Cached, so repeat views are instant."""
    row = pd.DataFrame([json.loads(row_json)])
    expl = load_explainer().explain(row)
    return {"base": expl.base_price, "pred": float(expl.predicted_price[0]),
            "steps": X.dollar_steps(expl, 0).to_dict("records"),
            "check": expl.additivity_error()}


R = load_reports()
if R is None:
    st.error("The saved results are missing. Run `python -m hdb.explain_report` first.")
    notices.stop_page()
S = R["summary"]

HEAD = ui.header("How the price is worked out", "See which details push an estimate up or down",
                 "how", wide=True,
                 has_figure=True)
strongest = R["gi"].sort_values("approx_pct_effect").iloc[-1]
ui.figure(HEAD, f"{words.DETAILS[strongest['feature']]} matters most",
          f"{strongest['approx_pct_effect']:.0f}%", "typical change")


def what_matters_most() -> None:
    gi, perm = R["gi"], R["perm"]
    a, b = st.columns(2)
    with a:
        st.markdown("### How much does each detail change the estimate?")
        g = gi.assign(plain=gi["feature"].map(words.DETAILS)).sort_values("approx_pct_effect")
        top = g.iloc[-1]
        ui.takeaway(f"{top['plain']} changes estimates the most: typically by about "
                    f"{top['approx_pct_effect']:.0f}%.")
        fig = px.bar(g, x="approx_pct_effect", y="plain", orientation="h",
                     color_discrete_sequence=[TEAL],
                     labels={"approx_pct_effect": "Typical change in the estimate (%)",
                             "plain": "Detail"})
        fig.update_xaxes(ticksuffix="%")
        show(fig, 400, legend=False)
        ui.explain("Based on 300 flats sold in 2026. Each change is measured from the starting "
                   "point, the average estimate for 100 past sales. It can be up or down: the next "
                   "tab shows which.")
    with b:
        st.markdown("### What happens if we scramble one detail?")
        where = st.segmented_control("Tested on", ["2025 sales", "2017–2024 sales"],
                                     default="2025 sales", key="perm_on") or "2025 sales"
        src = perm if where == "2025 sales" else R["perm_train"]
        p = src[src["kind"] == "single"].assign(
            plain=lambda d: d["columns"].map(words.DETAILS)).sort_values("mae_increase")
        top = p.iloc[-1]
        ui.takeaway(f"Scrambling {in_sentence(top['plain'])} hurts the most: the average miss "
                    f"grows by {money(top['mae_increase'])}.")
        fig = px.bar(p, x="mae_increase", y="plain", orientation="h",
                     error_x="mae_increase_std", color_discrete_sequence=[AMBER],
                     labels={"mae_increase": "Growth in the average miss (Singapore dollars)",
                             "plain": "Detail"})
        fig.update_xaxes(**SGD)
        show(fig, 352, legend=False)
        ui.explain("We mix up one detail between flats and see how much worse the estimates get. "
                   "The more they get worse, the more the estimator relies on that detail.")
        ui.more("We repeat the mixing 5 times. The thin lines show how much the result varies."
                "<br><br><b>2025 sales</b> are ones it had not learned from. Sale date and the "
                "price index show 0 there, because every 2025 date is later than the sales it "
                "learned from, so it treats them all alike.<br><br><b>2017–2024 sales</b> cover "
                "many years, so they show how much it relies on time. But it has already learned "
                "from those sales.")
    a, b = st.columns(2)
    with a:
        st.markdown("### Details that tell us the same thing")
        pg = perm[perm["kind"] == "group"]
        singles = perm.set_index("columns")["mae_increase"]
        rows = []
        for _, r in pg.iterrows():
            parts = r["columns"].split("+")
            rows.append({"Details": " and ".join([
                             words.DETAILS[parts[0]],
                             *(in_sentence(words.DETAILS[c]) for c in parts[1:])]),
                         "Scrambled together": money(r["mae_increase"]),
                         "Scrambled one at a time, added up": money(sum(singles.get(c, 0)
                                                                        for c in parts))})
        st.table(pd.DataFrame(rows).set_index("Details"))
        ui.explain("The numbers show how much the average miss grows. When two details are alike, "
                   "scrambling one does less harm, because the estimator can use the other.")
    with b:
        st.markdown("### Do these details and the price rise together?")
        ui.explain("+1 means they always rise together, and 0 means no clear link. This looks at "
                   "each "
                   "detail alone, while our estimator looks at all of them together. Neither one "
                   "proves what <b>causes</b> a price to change.")
        c = R["corr"].copy()
        c["rank"] = c["feature"].map({f: i + 1 for i, f in enumerate(gi["feature"])})
        c["plain"] = c["feature"].map(words.DETAILS)
        st.dataframe(c[["plain", "spearman_with_price", "rank"]], hide_index=True,
                     width="stretch", column_config={
                         "plain": "Detail",
                         "spearman_with_price": number("Link with price in 2025", format="%.2f"),
                         "rank": number(f"Importance to our estimator (1 to {len(gi)}, 1 is "
                                        "highest)")})


def effect_on_each_sale() -> None:
    sv = R["shap"]
    order = R["gi"]["feature"].tolist()
    a, b = st.columns(2)
    with a:
        st.markdown("### How did each detail change 300 real estimates?")
        first = (np.exp(sv[f"shap_{order[0]}"]) - 1) * 100
        ui.takeaway(f"{words.DETAILS[order[0]]} mattered most: it moved estimates by between "
                    f"{first.min():+.0f}% and {first.max():+.0f}%.")
        rng = np.random.default_rng(0)
        fig = go.Figure()
        for k, f in enumerate(order[::-1]):
            eff = (np.exp(sv[f"shap_{f}"]) - 1) * 100
            y = k + rng.uniform(-0.32, 0.32, len(sv))
            if f in NUMERIC:
                vals = sv[f].astype(float)
                fig.add_scatter(x=eff, y=y, mode="markers", showlegend=False,
                                marker=dict(size=5, color=vals.rank(pct=True),
                                            colorscale=theme.c("low_high"),
                                            cmin=0, cmax=1, opacity=0.75,
                                            colorbar=dict(title="Value", tickvals=[0, 1],
                                                          ticktext=["Low", "High"], len=0.6)
                                            if k == 0 else None, showscale=k == 0),
                                customdata=np.c_[[describe_input(f, v) for v in vals]],
                                hovertemplate=f"{words.DETAILS[f]}: "
                                "%{customdata[0]}<br>Change: %{x:+.1f}%<extra></extra>")
            else:
                fig.add_scatter(x=eff, y=y, mode="markers", showlegend=False,
                                marker=dict(size=5, color=SLATE, opacity=0.55),
                                customdata=np.c_[sv[f].astype(str)],
                                hovertemplate=f"{words.DETAILS[f]}: %{{customdata[0]}}<br>"
                                "Change: %{x:+.1f}%<extra></extra>")
        fig.add_vline(x=0, line_color=theme.c("muted"))
        fig.update_yaxes(title="Detail", tickvals=list(range(len(order))),
                         ticktext=[words.DETAILS[f] for f in order[::-1]],
                         gridcolor=theme.c("grid"))
        fig.update_xaxes(title="Change in the estimate (%)", ticksuffix="%")
        show(fig, 520, legend=False)
        ui.explain("Each dot is one flat sold in 2026. Dots on the right were pushed up by that "
                   "detail, and dots on the left were pushed down. Red means a high value, such "
                   "as a "
                   "high floor, and blue means a low one. Grey is for details without numbers, "
                   "such "
                   "as town.")
    with b:
        st.markdown("### Look at one detail")
        pick = st.selectbox("Detail", [f for f in order if f in NUMERIC],
                            format_func=words.DETAILS.get, key="dep")
        effect = (np.exp(sv[f"shap_{pick}"]) - 1) * 100
        link = sv[pick].astype(float).corr(effect, method="spearman")
        low_word, high_word = {"time_index": ("Earlier", "later"),
                               "lease_commence_year": ("Earlier", "later")}.get(
                                   pick, ("Lower", "higher"))
        ui.takeaway(f"{high_word.capitalize()} values usually pushed the estimate up." if link > 0.3
                    else f"{high_word.capitalize()} values usually pushed the estimate down."
                    if link < -0.3 else
                    f"There is no simple rule here: {low_word.lower()} and {high_word} values "
                    "could "
                    "both push the estimate up or down.")
        x_axis = sv[pick]
        if pick == "time_index":  # months since January 2017, shown as dates
            x_axis = [pd.Timestamp(year=F.MODEL_START_YEAR + int(v) // 12, month=int(v) % 12 + 1,
                                   day=1) for v in sv[pick]]
        fig = px.scatter(sv.assign(value=x_axis, effect=effect), x="value", y="effect",
                         color="flat_type", opacity=0.7,
                         labels={"value": UNITS.get(pick, words.DETAILS[pick]),
                                 "effect": "Change in the estimate (%)", "flat_type": "Flat type"})
        fig.add_hline(y=0, line_color=SLATE)
        fig.update_yaxes(ticksuffix="%")
        show(fig, 444)
        ui.explain("Each dot is one of the same 300 flats. Above the line, this detail pushed the "
                   "estimate up. Below it, down.")
    a, b = st.columns(2)
    for col, data, name, field, height in (
            (a, R["cat_town"], "town", "town", 640), (b, R["cat_type"], "flat type",
                                                      "flat_type", 360)):
        with col:
            st.markdown(f"### Average effect of the {name}")
            d = data.sort_values("pct_effect")
            up, down = d.iloc[-1], d.iloc[0]
            ui.takeaway(f"{display_name(up[field])} pushed estimates up the most "
                        f"({up['pct_effect']:+.0f}%) and {display_name(down[field])} down the most "
                        f"({down['pct_effect']:+.0f}%).")
            fig = px.bar(d, x="pct_effect", y=field, orientation="h",
                         color=np.where(d["pct_effect"] >= 0, "up", "down"),
                         color_discrete_map={"up": TEAL, "down": RED},
                         hover_data={"size": True},
                         labels={"pct_effect": "Average change in the estimate (%)",
                                 field: name.capitalize(), "size": "Flats"})
            fig.update_xaxes(ticksuffix="%")
            fig.update_yaxes(categoryorder="array", categoryarray=d[field].astype(str).tolist())
            show(fig, height, legend=False)
    ui.explain("Some groups have only a few of the 300 flats. For example, Bukit Timah, Marine "
               "Parade and Central Area have 1–5 each, so their averages are rough. The flat type "
               "effect is small because the size of the flat already tells the estimator most of "
               "it.")


def explain_one_flat() -> None:
    examples = R["examples"]
    mode = st.segmented_control("Choose a flat", ["Examples", "Any 2026 sale"],
                                default="Examples", key="mode") or "Examples"
    if mode == "Examples":
        name = st.selectbox("Example", [e["example"] for e in examples], key="ex",
                            format_func=lambda e: EXAMPLES.get(e, e))
        e = next(x for x in examples if x["example"] == name)
        row = {**e["inputs"]}
        actual, month = e["actual_price"], e["month"]
    else:
        test = load_test()
        c1, c2, c3 = st.columns(3)
        town = c1.selectbox("Town", sorted(test["town"].unique()), key="t_town",
                            index=sorted(test["town"].unique()).index("TAMPINES"),
                            format_func=display_name)
        types = sorted(test.loc[test["town"] == town, "flat_type"].unique())
        ftype = c2.selectbox("Flat type", types, key="t_type",
                             index=types.index("4 ROOM") if "4 ROOM" in types else 0,
                             format_func=display_name)
        cand = test[(test["town"] == town) & (test["flat_type"] == ftype)].reset_index(drop=True)
        k = c3.number_input(f"Sale number (1–{len(cand)})", 1, len(cand), 1, key="t_k") - 1
        r = cand.iloc[int(k)]
        row = {f: (r[f] if isinstance(r[f], str) else float(r[f]))
               for f in load_explainer().features}
        actual, month = float(r["resale_price"]), r["month"].strftime("%Y-%m")

    res = explain_row(json.dumps(row, sort_keys=True))
    steps = words.label_steps(pd.DataFrame(res["steps"]))
    gap = (res["pred"] / actual - 1) * 100
    ui.facts([
        ("Starting point", money(res["base"]), "average estimate for 100 past sales"),
        ("Our estimate", money(res["pred"]), f"for a sale in {pd.Timestamp(month):%B %Y}"),
        ("Real price", money(actual),
         f"our estimate was {abs(gap):.1f}% too {'high' if gap > 0 else 'low'}"),
        ("Do the steps add up?", "✓ Yes" if res["check"] < 1e-6 else "✗ No",
         "starting point + every step = our estimate"),
    ])

    st.markdown("### How the estimate is built, step by step")
    top = steps.loc[steps["dollar_effect"].abs().idxmax()]
    ui.takeaway(f"{top['label']} made the biggest difference: about "
                f"{money(abs(top['dollar_effect']))} "
                f"{'up' if top['dollar_effect'] > 0 else 'down'}.")
    labels = ["Starting point"] + steps["label"].tolist() + ["Our estimate"]
    fig = go.Figure(go.Waterfall(
        x=labels, measure=["absolute"] + ["relative"] * len(steps) + ["total"],
        y=[res["base"]] + steps["dollar_effect"].tolist() + [0],
        text=[money(res["base"])] + [f"{v:+,.0f}" for v in steps["dollar_effect"]]
        + [money(res["pred"])], textposition="outside",
        increasing=dict(marker_color=TEAL), decreasing=dict(marker_color=RED),
        totals=dict(marker_color=BLUE), connector=dict(line=dict(color=SLATE))))
    lo = min(res["base"], res["pred"], res["base"] + steps["dollar_effect"].cumsum().min())
    hi = max(res["base"], res["pred"], res["base"] + steps["dollar_effect"].cumsum().max())
    fig.update_yaxes(range=[lo * 0.85, hi * 1.1], title="Price (Singapore dollars)", **SGD)
    fig.update_xaxes(title="Detail of the flat")
    show(fig, 460, legend=False)
    ui.explain("Green bars push the estimate up and red bars push it down, biggest first.")

    up = steps[steps["dollar_effect"] > 0]
    down = steps[steps["dollar_effect"] < 0]

    def lines(df, cls):
        items = []
        for _, r in df.iterrows():
            value = describe_input(r["feature"], row[r["feature"]])
            sign = "+" if r["dollar_effect"] > 0 else "−"
            items.append(f"<li><span class='{cls}'>{r['label']}</span> ({value}): "
                         f"{r['pct_effect']:+.1f}%, about {sign}\\${abs(r['dollar_effect']):,.0f}"
                         "</li>")
        return "".join(items)

    a, b = st.columns(2)
    a.markdown("**Pushed the estimate up**<ul>" + (lines(up, "factor-up") or "<li>Nothing</li>")
               + "</ul>", unsafe_allow_html=True)
    b.markdown("**Pushed the estimate down**<ul>" + (lines(down, "factor-down")
                                                     or "<li>Nothing</li>")
               + "</ul>", unsafe_allow_html=True)
    ui.note("These steps show how <b>our estimator</b> reached its answer. They are not promises "
            "about real prices: a higher floor, for example, may not change a real price by "
            "exactly this amount.", "caution")
    if row.get("lease_commence_year", 0) > 2021:
        ui.note("This flat's lease began after 2021, later than any flat our estimator learned "
                "from. It has to guess from older flats, so this estimate is less reliable.",
                "caution")


def details_that_overlap() -> None:
    ov = R["overlap"].assign(plain=lambda d: d["feature_set"].map(SETS).fillna(d["feature_set"]))
    piv = ov.pivot(index="plain", columns="validation_year", values="mae")
    piv = piv.loc[ov["plain"].drop_duplicates()]
    base = piv.iloc[0]  # first row = the selected model
    change = ((piv / base - 1) * 100).mean(axis=1)
    a, b = st.columns([1.2, 1])
    with a:
        st.markdown("### Should we leave out a detail that repeats another?")
        worst = change.idxmax()
        ui.takeaway(f"{worst}: the average miss grew by {change[worst]:.1f}%, the worst result. "
                    "Lower bars are better.")
        long = piv.reset_index().melt(id_vars="plain", var_name="year", value_name="mae")
        long["year"] = long["year"].astype(str)
        fig = px.bar(long, x="plain", y="mae", color="year", barmode="group",
                     color_discrete_sequence=[SLATE, TEAL, AMBER],
                     labels={"plain": "Details used", "mae": "Average miss (Singapore dollars)",
                             "year": "Tested on"})
        fig.update_yaxes(**SGD)
        show(fig, 420)
        ui.explain("Each version learned only from years before the one it was tested on. For "
                   "example, "
                   "the 2023 test learned from 2017–2022. The final 2026 check was not used here.")
    with b:
        tbl = pd.DataFrame({f"Average miss in {y}": piv[y].map(money) for y in piv.columns})
        tbl["Change from the version we use"] = [f"{v:+.1f}%" for v in change]
        tbl.index.name = "Details used"
        st.table(tbl)
    oi = S["overlap_info"]
    a, b = st.columns(2)
    with a:
        r2 = oi["remaining_lease_from_lease_start_and_date"]
        ui.note("<b>Years left and the year the lease began:</b> we can work out the years left "
                "from the year the lease began and the sale date, on average to within "
                f"{r2['mae_years']:.2f} years. They tell us almost the same thing.")
    with b:
        fa = oi["flat_type_from_floor_area"]
        ui.note("<b>Flat type and size:</b> from the size alone, we can tell the flat type of "
                f"{fa['accuracy_2025'] * 100:.1f}% of flats sold in 2025. Always guessing the most "
                f"common type is right {fa['majority_class_accuracy_2025'] * 100:.1f}% of the "
                "time. They tell us much of the same thing, but not all of it.")
    st.markdown("### Usual size of each flat type")
    st.dataframe(R["areas"], hide_index=True, width="stretch", column_config={
        "flat_type": "Flat type",
        "p5_sqm": number("Only 5% are smaller than (square metres)", format="%.0f"),
        "median_sqm": number("Median size (square metres)", format="%.0f"),
        "p95_sqm": number("Only 5% are larger than (square metres)", format="%.0f")})


def limits() -> None:
    st.container(key="reading_limits").markdown(
        """
        ### When to trust an estimate less
        **Very new flats.** Our estimator has not learned from any flat with a lease that began
        after 2021. It treats newer flats like the newest ones it knows. New Bedok flats (lease
        began 2022) sold in 2026 were typically estimated about 16% too low, and more than a third
        were over 20% too low.

        **Rare flats.** Terrace, multi-generation, 1-room and some special flats have only a few
        sales each year, so there is little to learn from and the misses are larger.

        **When prices move fast.** The estimator learns from past sales, the sale date and last
        quarter's price index, so it is slow to catch up. In 2021, 2022 and 2024, when prices rose
        fast, its estimates were too low.

        **It is not an official valuation.** It does not see the flat's condition, renovation, view,
        direction, exact address or what is nearby. HDB's valuation process is separate and may
        give a different answer.

        ### About these explanations
        - They explain **our estimator**, not the housing market. They do not show what causes
          prices.
        - Each step is measured from a starting point: 100 past sales. Other sales would give
          slightly different numbers.
        - When two details tell us the same thing, they share the credit, and there is more than one
          fair way to split it.
        """)
    stab = S["checks"]["background_stability"]
    ui.note(f"<b>We checked this.</b> With 300 different past sales as the starting point, the "
            f"effects changed by {stab['mean_abs_diff_pct_points']:.2f} percentage points on "
            "average. The most important detail stayed the same for "
            f"{stab['same_top_input_share'] * 100:.0f}% of the {stab['rows']} flats we tested.")


def how_it_works() -> None:
    bm = S["benchmark"]
    st.container(key="reading_how").markdown(
        f"""
        ### How we share out the credit
        Imagine {bm['inputs']} people carrying a table. How much did each one help? You could try
        every possible team and see what changes when one person joins. We do the same with the
        {bm['inputs']} details of a flat.

        1. Start from the average estimate for {bm['background_size']} past sales.
        2. Try every mix of the {bm['inputs']} details, {bm['combinations']} in all. Each mix uses
           some details from this flat and the rest from the past sales.
        3. For each detail, take the average change when it switches to this flat's value.
        4. Check that the starting point plus every step equals the estimate exactly.

        We tested this against answers worked out by hand.
        """)
    ui.facts([
        ("Mixes we try for each flat", f"{bm['combinations']}",
         f"every on or off choice of {bm['inputs']} details"),
        ("Estimates we make for each flat", f"{bm['model_evaluations_per_row']:,}",
         f"{bm['combinations']} mixes × {bm['background_size']} past sales"),
    ])
    with st.expander("Technical names"):
        ui.explain(
            f"<b>{words.SHAP}</b>: {words.SHAP_MEANING}. We work out the exact values with our own "
            "code (<code>hdb.explain.ExactShapley</code>), not the usual <code>shap</code> "
            "library, because that library could not be loaded on the computer used to build "
            "this.<br>"
            "<b>Gradient Boosting</b>: the method behind our estimator. It builds many small "
            "decision trees, each one correcting the last.<br>"
            "<b>Baseline</b>: the starting point.<br>"
            "<b>Global importance</b>: what matters most.<br>"
            "<b>Permutation importance</b>: what happens if we scramble one detail.<br>"
            "<b>Spearman correlation</b>: whether two things rise and fall in the same order.<br>"
            f"<b>{words.MAE}</b>: {words.MAE_MEANING}.<br>"
            "<b>Log scale</b>: the estimator learns the logarithm of the price, so the effects are "
            "percentages. The dollar steps apply them one after another, largest first.")


PARTS = {
    "What matters most": what_matters_most,
    "Effect on each sale": effect_on_each_sale,
    "Explain one flat": explain_one_flat,
    "Details that overlap": details_that_overlap,
    "Limits": limits,
    "How it works": how_it_works,
}
with ui.full():
    st.container(key="intro").caption(
        f"Our estimator uses {len(S['model']['inputs'])} details of a flat and learned from sales "
        "in 2017–2025. **Starting point:** the average estimate for 100 of those flats, picked at "
        f"random: {money(S['checks']['baseline_price'])}. This page shows how **our estimator** "
        "reaches a price. It does not prove what causes real prices, and estimates are not HDB "
        "valuations.")
    tabs = st.tabs(list(PARTS), key="reason_tab", on_change="rerun")
    for tab, draw in zip(tabs, PARTS.values(), strict=True):
        if tab.open:  # only the open part is worked out
            with tab:
                draw()
