"""Generate Explainable AI outputs for the selected Gradient Boosting model (Milestone 5).

Usage:
    python -m hdb.explain_report          # about 5-7 minutes

What it does (the trained model is never changed):
1. Exact SHAP values (custom implementation, see hdb.explain) for a sample of 2026 sales,
   using the saved final model. Prices are NOT used, so this is not evaluation or selection.
2. Check that SHAP values add up to each prediction, and how stable they are when the
   reference sample changes.
3. Permutation importance on 2025 validation, using the validation-stage model (trained on
   2017-2024 with the selected setup; its validation MAE must match Milestone 4 exactly).
4. Overlapping-input study on validation years 2023-2025 only (never 2026).
5. Worked explanations for a few real 2026 sales.
"""

from __future__ import annotations

import json
import logging
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from hdb import config, eda  # noqa: E402
from hdb import evaluate as E  # noqa: E402
from hdb import explain as X  # noqa: E402
from hdb import features as F  # noqa: E402
from hdb.logging_utils import setup_logging  # noqa: E402
from hdb.models import build_model  # noqa: E402
from hdb.selection import load_metadata, load_selected  # noqa: E402

log = logging.getLogger("hdb.explain_report")

OUT = config.REPORTS_DIR / "xai"
FIG = OUT / "figures"
BACKGROUND_SIZE = 100
GLOBAL_SAMPLE = 300
SEED = 0
TEAL, AMBER, RED, SLATE, BLUE = "#0f766e", "#b45309", "#dc2626", "#64748b", "#2563eb"
# Explanations always describe the currently selected model (reports/selected_model/).
# The earlier 9-input explanations are archived in reports/archive/xai_m4_9_inputs/.


def selected_setup() -> dict:
    meta = load_metadata()
    return {"features": meta["input_features"], "index_col": meta["index_col"],
            "params": meta["params"],
            "validation_mae": meta["validation_2025_mae_trained_2017_2024"]}


def fit_selected(train: pd.DataFrame, features: list[str] | None = None):
    s = selected_setup()
    model = build_model("gradient_boosting", features or s["features"], s["index_col"],
                        **s["params"])
    return model.fit(train, train[F.TARGET])


# ---------------------------------------------------------------- examples

def pick_examples(test: pd.DataFrame, preds: np.ndarray) -> pd.DataFrame:
    """Choose a few real 2026 sales that illustrate different situations."""
    d = test.assign(predicted=preds)
    rules = {
        "Typical 4-room flat in Tampines":
            (d["town"] == "TAMPINES") & (d["flat_type"] == "4 ROOM")
            & d["storey_mid"].between(5, 12),
        "High-floor 4-room flat in Queenstown":
            (d["town"] == "QUEENSTOWN") & (d["flat_type"] == "4 ROOM") & (d["storey_mid"] >= 30),
        "Older 3-room flat with a short remaining lease":
            (d["flat_type"] == "3 ROOM") & (d["remaining_lease_years"] < 50),
        "New Bedok flat (lease start 2022, beyond training data)":
            (d["town"] == "BEDOK") & (d["lease_commence_year"] >= 2022),
    }
    picks = []
    for name, mask in rules.items():
        cand = d[mask]
        if cand.empty:
            continue
        # the sale closest to the group's median price (a representative case)
        idx = (cand["resale_price"] - cand["resale_price"].median()).abs().idxmin()
        picks.append(d.loc[[idx]].assign(example=name))
    return pd.concat(picks)


# ---------------------------------------------------------------- figures

def _style():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 12.5,
                         "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e5e7eb",
                         "font.size": 10})


def fig_importance(gi: pd.DataFrame, perm: pd.DataFrame) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    g = gi.iloc[::-1]
    a.barh(g["label"], g["approx_pct_effect"], color=TEAL)
    a.set_title("SHAP: average size of each input's effect")
    a.set_xlabel("Typical effect on the estimate (%)")
    p = perm[perm["kind"] == "single"].iloc[::-1]
    b.barh(p["label"], p["mae_increase"], color=AMBER)
    b.set_title("Permutation: error increase when shuffled")
    b.set_xlabel("Increase in MAE on 2025 validation (SGD)")
    fig.tight_layout()
    fig.savefig(FIG / "01_global_importance.png")
    plt.close(fig)


def fig_beeswarm(shap_df: pd.DataFrame, values_df: pd.DataFrame, order: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.6))
    rng = np.random.default_rng(0)
    for k, feat in enumerate(order[::-1]):
        sv = (np.exp(shap_df[feat]) - 1) * 100
        raw = values_df[feat]
        if pd.api.types.is_numeric_dtype(raw):
            r = raw.rank(pct=True).to_numpy()
            colors = plt.cm.coolwarm(r)
        else:
            colors = SLATE
        ax.scatter(sv, k + rng.uniform(-0.3, 0.3, len(sv)), s=7, c=colors, alpha=0.7,
                   linewidths=0)
    ax.axvline(0, color="#334155", lw=0.8)
    ax.set_yticks(range(len(order)), [X.FEATURE_LABELS[f] for f in order[::-1]])
    ax.set_xlabel("Effect on this flat's estimate (%), compared with the baseline")
    ax.set_title("SHAP summary: each dot is one 2026 sale (red = high value, blue = low; "
                 "grey = category)")
    fig.tight_layout()
    fig.savefig(FIG / "02_shap_summary.png")
    plt.close(fig)


def fig_waterfall(steps: pd.DataFrame, base: float, pred: float, title: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = ["Baseline"] + steps["label"].tolist() + ["Estimate"]
    level = base
    for k, (_, r) in enumerate(steps.iterrows(), start=1):
        color = TEAL if r["dollar_effect"] >= 0 else RED
        ax.bar(k, r["dollar_effect"], bottom=level, color=color)
        ax.text(k, level + r["dollar_effect"] + (6000 if r["dollar_effect"] >= 0 else -6000),
                f"{r['dollar_effect']:+,.0f}", ha="center",
                va="bottom" if r["dollar_effect"] >= 0 else "top", fontsize=8)
        level += r["dollar_effect"]
    ax.bar(0, base, color=SLATE)
    ax.bar(len(labels) - 1, pred, color=BLUE)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v/1000:,.0f}k"))
    lo = min(base, pred, base + steps["dollar_effect"].cumsum().min()) * 0.85
    ax.set_ylim(lo, max(base, pred, base + steps["dollar_effect"].cumsum().max()) * 1.08)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


def fig_overlap(overlap: pd.DataFrame) -> None:
    piv = overlap.pivot(index="feature_set", columns="validation_year", values="mae")
    piv = piv.loc[overlap["feature_set"].drop_duplicates()]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.25
    for k, year in enumerate(piv.columns):
        ax.bar(np.arange(len(piv)) + (k - 1) * w, piv[year], w, label=str(year),
               color=[SLATE, TEAL, AMBER][k % 3])
    ax.set_xticks(range(len(piv)), piv.index)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v/1000:,.0f}k"))
    ax.set_title("Validation MAE with and without overlapping inputs (lower is better)")
    ax.legend(title="Validation year")
    fig.tight_layout()
    fig.savefig(FIG / "04_overlap_experiments.png")
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> int:
    setup_logging()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    _style()
    t_start = time.perf_counter()
    summary: dict = {}

    data = F.prepare_model_data(eda.load_resale(), eda.load_price_index())
    parts = F.split(data)
    train_full = pd.concat([parts["train"], parts["validation"]], ignore_index=True)
    test = parts["test"]
    model, meta = load_selected()  # checks the saved model matches its metadata
    log.info("Explaining: %s (%s)", meta["name"], meta["model_file"])
    summary["model"] = {"name": meta["name"], "file": meta["model_file"],
                        "inputs": meta["input_features"]}

    # 1. SHAP for the final model -------------------------------------------------------
    background = X.sample_background(train_full, BACKGROUND_SIZE, SEED)
    explainer = X.ModelExplainer(model, background)
    sample = test.sample(GLOBAL_SAMPLE, random_state=SEED).reset_index(drop=True)
    t0 = time.perf_counter()
    expl = explainer.explain(sample)
    secs = time.perf_counter() - t0
    summary["benchmark"] = {
        "background_size": BACKGROUND_SIZE, "rows_explained": GLOBAL_SAMPLE,
        "inputs": len(explainer.features),
        "combinations": 2 ** len(explainer.features),
        "model_evaluations_per_row": int(2 ** len(explainer.features) * BACKGROUND_SIZE),
        "seconds_total": round(secs, 1), "seconds_per_row": round(secs / GLOBAL_SAMPLE, 3)}
    log.info("SHAP for %d rows: %.1fs (%.2fs per row)", GLOBAL_SAMPLE, secs,
             secs / GLOBAL_SAMPLE)

    # 2. Checks --------------------------------------------------------------------------
    pred_model = model.predict(sample)
    summary["checks"] = {
        "max_additivity_error_log": expl.additivity_error(),
        "max_diff_vs_model_predict_sgd": float(np.max(np.abs(expl.predicted_price - pred_model))),
        "baseline_log": expl.base_value, "baseline_price": expl.base_price,
        "background": f"{BACKGROUND_SIZE} random sales from 2017-2025 (seed {SEED})"}
    # stability: a second, larger, different background
    alt = X.ModelExplainer(model, X.sample_background(train_full, 300, SEED + 1))
    sub = sample.iloc[:20]
    a, b = expl.values[:20], alt.explain(sub).values
    summary["checks"]["background_stability"] = {
        "rows": 20, "compare": "background 100 (seed 0) vs 300 (seed 1)",
        "mean_abs_diff_pct_points": float(np.mean(np.abs((np.exp(a) - np.exp(b)) * 100))),
        "same_top_input_share": float(np.mean(np.argmax(np.abs(a), 1) == np.argmax(np.abs(b), 1)))}
    log.info("Checks: %s", summary["checks"])

    shap_df = expl.frame()
    gi = X.global_importance(expl)
    gi.to_csv(OUT / "global_importance_shap.csv", index=False)
    stored = sample[explainer.features + ["month", "resale_price"]].copy()
    stored["predicted_price"] = expl.predicted_price
    stored = pd.concat([stored.reset_index(drop=True),
                        shap_df.add_prefix("shap_")], axis=1)
    stored.to_parquet(OUT / "shap_values_2026_sample.parquet", index=False)
    background.to_parquet(OUT / "background.parquet", index=False)

    # 3. Permutation importance (validation model, 2025) -------------------------------
    val_model = fit_selected(parts["train"])
    val_mae = E.regression_metrics(parts["validation"][F.TARGET],
                                   val_model.predict(parts["validation"]))["mae"]
    summary["validation_model_mae"] = val_mae
    if abs(val_mae - selected_setup()["validation_mae"]) > 0.01:
        raise RuntimeError(f"Validation model differs from the selected model: MAE {val_mae}")
    feats = selected_setup()["features"]
    singles = {X.FEATURE_LABELS[f]: [f] for f in feats}
    candidate_groups = {
        "Sale date + price index (time)": ["time_index", "rpi_lag1"],
        "Lease start + remaining lease (age)": ["lease_commence_year", "remaining_lease_years"],
        "Flat type + floor area (size)": ["flat_type", "floor_area_sqm"]}
    # Only groups whose inputs are all used by the selected model
    groups = {k: v for k, v in candidate_groups.items() if set(v) <= set(feats)}
    perm = X.permutation_importance_mae(val_model, parts["validation"], {**singles, **groups},
                                        n_repeats=5, seed=SEED)
    perm["kind"] = np.where(perm["input"].isin(groups), "group", "single")
    perm["label"] = perm["input"]
    perm.to_csv(OUT / "permutation_importance_2025.csv", index=False)
    # Within one validation year, all sale dates lie beyond the training period, so the
    # model treats them identically and shuffling dates changes nothing. To see how much the
    # model relies on time ACROSS years, repeat on a sample of its training years.
    # (In-sample: may slightly overstate inputs the model fits closely.)
    tr_sample = parts["train"].sample(40_000, random_state=SEED)
    perm_tr = X.permutation_importance_mae(val_model, tr_sample, {**singles, **groups},
                                           n_repeats=5, seed=SEED)
    perm_tr["kind"] = np.where(perm_tr["input"].isin(groups), "group", "single")
    perm_tr["label"] = perm_tr["input"]
    perm_tr.to_csv(OUT / "permutation_importance_train_sample.csv", index=False)
    fig_importance(gi, perm)
    fig_beeswarm(shap_df, sample[explainer.features], gi["feature"].tolist())

    # Correlation with price vs importance (they are different things)
    corr = []
    for f in feats:
        if f in ("town", "flat_type", "flat_model"):
            continue
        corr.append({"feature": f, "label": X.FEATURE_LABELS[f],
                     "spearman_with_price": float(parts["validation"][f].corr(
                         parts["validation"][F.TARGET], method="spearman"))})
    pd.DataFrame(corr).to_csv(OUT / "correlation_vs_importance.csv", index=False)

    # Direction for categories: average SHAP per town and per flat type
    for cat in ["town", "flat_type", "flat_model"]:
        by = stored.groupby(cat)[f"shap_{cat}"].agg(["mean", "size"]).reset_index()
        by["pct_effect"] = (np.exp(by["mean"]) - 1) * 100
        by.sort_values("pct_effect").to_csv(OUT / f"category_effect_{cat}.csv", index=False)

    # 4. Overlapping inputs (validation years only) -------------------------------------
    tr = parts["train"]
    lin = LinearRegression().fit(tr[["lease_commence_year", "time_index"]],
                                 tr["remaining_lease_years"])
    vd = parts["validation"]
    pr = lin.predict(vd[["lease_commence_year", "time_index"]])
    overlap_info = {
        "remaining_lease_from_lease_start_and_date": {
            "r2": float(1 - np.sum((vd["remaining_lease_years"] - pr) ** 2)
                        / np.sum((vd["remaining_lease_years"]
                                  - vd["remaining_lease_years"].mean()) ** 2)),
            "mae_years": float(np.mean(np.abs(vd["remaining_lease_years"] - pr)))}}
    clf = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(
        tr[["floor_area_sqm"]], tr["flat_type"])
    overlap_info["flat_type_from_floor_area"] = {
        "accuracy_2025": float((clf.predict(vd[["floor_area_sqm"]]) == vd["flat_type"]).mean()),
        "majority_class_accuracy_2025": float(vd["flat_type"].value_counts(normalize=True)
                                              .iloc[0])}
    ranges = tr.groupby("flat_type")["floor_area_sqm"].quantile([0.05, 0.5, 0.95]).unstack()
    ranges.columns = ["p5_sqm", "median_sqm", "p95_sqm"]
    ranges.reset_index().to_csv(OUT / "floor_area_by_flat_type.csv", index=False)
    summary["overlap_info"] = overlap_info

    sets = {f"Selected ({len(feats)} inputs)": feats,
            "Plus remaining lease (Milestone 4)": feats + ["remaining_lease_years"],
            "Without lease start year": [f for f in feats if f != "lease_commence_year"],
            "Without flat type": [f for f in feats if f != "flat_type"]}
    rows = []
    for name, fs in sets.items():
        for year in (2023, 2024, 2025):
            train_y = data[data["year"] < year]
            val_y = data[data["year"] == year]
            m = fit_selected(train_y, fs)
            rows.append({"feature_set": name, "validation_year": year,
                         **E.regression_metrics(val_y[F.TARGET], m.predict(val_y))})
        log.info("Overlap experiment done: %s", name)
    overlap = pd.DataFrame(rows)
    overlap.to_csv(OUT / "overlap_experiments.csv", index=False)
    fig_overlap(overlap)

    # 5. Worked examples --------------------------------------------------------------
    ex = pick_examples(test, model.predict(test))
    ex_expl = explainer.explain(ex)
    examples = []
    for k, (_, row) in enumerate(ex.iterrows()):
        steps = X.dollar_steps(ex_expl, k)
        examples.append({
            "example": row["example"], "month": row["month"].strftime("%Y-%m"),
            "inputs": {f: (row[f] if isinstance(row[f], str) else float(row[f]))
                       for f in explainer.features},
            "storey_range": row["storey_range"], "actual_price": float(row["resale_price"]),
            "baseline_price": ex_expl.base_price,
            "predicted_price": float(ex_expl.predicted_price[k]),
            "steps": steps.to_dict("records"),
            "additivity_error_log": float(abs(ex_expl.base_value + ex_expl.values[k].sum()
                                              - ex_expl.raw_prediction[k]))})
        if k == 0:
            fig_waterfall(steps, ex_expl.base_price, float(ex_expl.predicted_price[k]),
                          f"Why this estimate? {row['example']} "
                          f"(estimate \\${ex_expl.predicted_price[k]:,.0f}, "
                          f"actual \\${row['resale_price']:,.0f})", "03_waterfall_example.png")
    (OUT / "examples.json").write_text(json.dumps(examples, indent=2, default=str), "utf-8")

    summary["runtime_minutes"] = round((time.perf_counter() - t_start) / 60, 1)
    (OUT / "xai_summary.json").write_text(json.dumps(summary, indent=2, default=str), "utf-8")
    log.info("Finished in %.1f minutes", summary["runtime_minutes"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
