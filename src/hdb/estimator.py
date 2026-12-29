"""Logic behind the price estimator interface (Milestone 6).

Everything here is plain Python and testable without Streamlit:
- form options learned from the selected model's training data (2017-2025),
- warnings for unusual inputs,
- a "likely range" around the estimate, based on the selected setup's 2025 validation errors
  (the 2026 test data is NOT used, so it stays an untouched test),
- the exact SHAP explanation turned into plain-English factors,
- recent comparable real sales (for context only; not used by the model).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hdb import config
from hdb import explain as X
from hdb import features as F
from hdb.predict import FlatDetails, ModelInput, build_model_input

VALIDATION_PREDICTIONS = (config.REPORTS_DIR / "experiments" / "no_remaining_lease"
                          / "predictions_validation_2025.parquet")
RARE_COMBINATION = 50       # fewer training sales than this -> "rare" warning
RANGE_COVERAGE = 0.80       # likely range covers 80% of validation errors


# ---------------------------------------------------------------- form options

@dataclass
class FormOptions:
    towns: list[str]
    flat_types: list[str]
    models_by_type: dict[str, list[str]]
    combo_counts: dict[tuple[str, str], int]
    storey_ranges: list[str]
    area_stats: pd.DataFrame            # per flat type: p5, median, p95
    lease_median: dict[str, int]        # per flat type
    max_lease_in_training: int
    latest_month: pd.Timestamp          # last complete month in the data


def form_options(data: pd.DataFrame, metadata: dict) -> FormOptions:
    """Build dropdown choices and defaults from the training period (2017-2025)."""
    train = data[data["year"] <= F.VALIDATION_YEAR]
    cats = metadata["categories"]
    counts = train.groupby(["flat_type", "flat_model"]).size()
    models_by_type = {ft: sorted(counts.loc[ft].index.tolist()) for ft in cats["flat_type"]
                      if ft in counts.index.get_level_values(0)}
    area = train.groupby("flat_type")["floor_area_sqm"].quantile([0.05, 0.5, 0.95]).unstack()
    area.columns = ["p5", "median", "p95"]
    return FormOptions(
        towns=list(cats["town"]),
        flat_types=list(cats["flat_type"]),
        models_by_type=models_by_type,
        combo_counts={k: int(v) for k, v in counts.items()},
        storey_ranges=sorted(train["storey_range"].astype(str).unique()),
        area_stats=area,
        lease_median=train.groupby("flat_type")["lease_commence_year"].median()
        .round().astype(int).to_dict(),
        max_lease_in_training=int(metadata["lease_commence_year_range_in_training"][1]),
        latest_month=pd.Timestamp(data["month"].max()),
    )


def form_options_from_summary(form: pd.DataFrame, latest_month: pd.Timestamp, metadata: dict
                              ) -> FormOptions:
    """The same choices and defaults as `form_options`, from the small summary file."""
    def part(kind: str) -> pd.DataFrame:
        return form[form["kind"] == kind]

    cats, design, lease = metadata["categories"], part("design"), part("lease")
    counts = {(r.flat_type, r.name_): int(r.value)
              for r in design.rename(columns={"name": "name_"}).itertuples()}
    models_by_type = {ft: sorted(m for t, m in counts if t == ft) for ft in cats["flat_type"]}
    return FormOptions(
        towns=list(cats["town"]),
        flat_types=list(cats["flat_type"]),
        models_by_type={t: m for t, m in models_by_type.items() if m},
        combo_counts=counts,
        storey_ranges=part("storey")["name"].tolist(),
        area_stats=part("size").pivot(index="flat_type", columns="name", values="value")[
            ["p5", "median", "p95"]],
        lease_median=dict(zip(lease["flat_type"], lease["value"].round().astype(int),
                              strict=True)),
        max_lease_in_training=int(metadata["lease_commence_year_range_in_training"][1]),
        latest_month=pd.Timestamp(latest_month),
    )


_SPECIAL_WORDS = {"DBSS": "DBSS", "S1": "S1", "S2": "S2", "3GEN": "3Gen"}


def display_name(value: str) -> str:
    """Readable labels: 'MODEL A' -> 'Model A', 'DBSS' -> 'DBSS', 'TYPE S1' -> 'Type S1',
    'KALLANG/WHAMPOA' -> 'Kallang/Whampoa', 'IMPROVED-MAISONETTE' -> 'Improved-Maisonette'."""
    return re.sub(r"[A-Za-z0-9]+",
                  lambda m: _SPECIAL_WORDS.get(m.group(0).upper(), m.group(0).capitalize()),
                  str(value))


def parse_storey_range(text: str) -> tuple[int, int]:
    lo, sep, hi = text.partition(" TO ")
    if not sep:
        raise ValueError(f"Storey range must look like '07 TO 09', got {text!r}")
    return int(lo), int(hi)


def remaining_lease_years(lease_start: int, sale_month: pd.Timestamp) -> float:
    """Display only: 99-year lease, assuming a mid-year start (same rule as the data pipeline)."""
    return 99 - (sale_month.year + (sale_month.month - 1) / 12 - (lease_start + 0.5))


# ---------------------------------------------------------------- warnings

def input_warnings(details: FlatDetails, opts: FormOptions) -> list[str]:
    """Plain-English cautions about inputs the model has little experience with."""
    out = []
    if details.lease_commence_year > opts.max_lease_in_training:
        out.append(
            f"This flat's lease began in {details.lease_commence_year}. The newest flats our "
            f"estimator learned from began in {opts.max_lease_in_training}, so this estimate is "
            "less reliable and is likely to be too low "
            "(new Bedok flats sold in 2026 were typically estimated about 16% too low).")
    n = opts.combo_counts.get((details.flat_type, details.flat_model), 0)
    ftype, fmodel = details.flat_type.lower(), display_name(details.flat_model)
    if n == 0:
        out.append(f"No {ftype} flats of the design '{fmodel}' were sold in 2017–2025. "
                   "Treat the estimate with caution.")
    elif n < RARE_COMBINATION:
        out.append(f"Only {n} {ftype} '{fmodel}' flats were sold in 2017–2025, so our "
                   "estimator had few examples to learn from.")
    if details.flat_type in opts.area_stats.index:
        s = opts.area_stats.loc[details.flat_type]
        if not s["p5"] <= details.floor_area_sqm <= s["p95"]:
            out.append(f"{details.floor_area_sqm:.0f} square metres is unusual for a "
                       f"{details.flat_type.lower()} flat (typical {s['p5']:.0f}–{s['p95']:.0f}"
                       "). Check the size.")
    if details.storey_upper > 51:
        out.append("Our estimator has not learned from floors above 51, so be careful with "
                   "this estimate.")
    return out


# ---------------------------------------------------------------- likely range

def error_quantiles(path=VALIDATION_PREDICTIONS, coverage: float = RANGE_COVERAGE
                    ) -> dict[str, float]:
    """Relative errors (prediction / actual - 1) of the selected setup on 2025 validation."""
    v = pd.read_parquet(path)
    rel = v["pred_experimental"] / v["resale_price"] - 1
    lo_q, hi_q = (1 - coverage) / 2, 1 - (1 - coverage) / 2
    return {"low": float(rel.quantile(lo_q)), "high": float(rel.quantile(hi_q)),
            "within_10pct": float((rel.abs() <= 0.10).mean()), "coverage": coverage,
            "rows": int(len(rel))}


def likely_range(estimate: float, q: dict[str, float]) -> tuple[float, float]:
    """If prediction = actual x (1 + error), then actual = prediction / (1 + error)."""
    return estimate / (1 + q["high"]), estimate / (1 + q["low"])


# ---------------------------------------------------------------- explanation

@dataclass
class Estimate:
    price: float
    model_input: ModelInput
    remaining_lease: float
    warnings: list[str] = field(default_factory=list)
    range_low: float = 0.0
    range_high: float = 0.0
    base_price: float = 0.0
    steps: pd.DataFrame | None = None
    additivity_error: float = 0.0


def estimate(model, explainer: X.ModelExplainer | None, details: FlatDetails,
             rpi: pd.DataFrame, metadata: dict, opts: FormOptions, q: dict[str, float]
             ) -> Estimate:
    inp = build_model_input(details, rpi, metadata)  # validates inputs
    price = float(np.asarray(model.predict(inp.frame))[0])
    lo, hi = likely_range(price, q)
    est = Estimate(price=price, model_input=inp,
                   remaining_lease=remaining_lease_years(details.lease_commence_year,
                                                         details.sale_month),
                   warnings=input_warnings(details, opts), range_low=lo, range_high=hi)
    if explainer is not None:
        expl = explainer.explain(inp.frame)
        if not np.isclose(expl.predicted_price[0], price, rtol=1e-9):
            raise RuntimeError("Explanation does not match the model's prediction")
        est.base_price = expl.base_price
        est.steps = X.dollar_steps(expl, 0)
        est.additivity_error = expl.additivity_error()
    return est


def describe_value(feature: str, details: FlatDetails) -> str:
    return {
        "town": display_name(details.town),
        "flat_type": display_name(details.flat_type),
        "flat_model": display_name(details.flat_model),
        "floor_area_sqm": f"{details.floor_area_sqm:.0f} square metres",
        "storey_mid": f"floors {details.storey_lower}–{details.storey_upper}",
        "lease_commence_year": f"{details.lease_commence_year}",
        "time_index": f"{details.sale_month:%b %Y}",
        "rpi_lag1": "prices in the market before the sale",
    }.get(feature, feature)


def factor_sentences(steps: pd.DataFrame, details: FlatDetails, top: int = 3
                     ) -> tuple[list[str], list[str]]:
    """Top factors raising and lowering the estimate, in plain English."""
    def fmt(r):
        return (f"{r['label']} ({describe_value(r['feature'], details)}): "
                f"{r['pct_effect']:+.1f}%, about "
                f"{'+' if r['dollar_effect'] > 0 else '−'}${abs(r['dollar_effect']):,.0f}")
    up = steps[steps["dollar_effect"] > 0].sort_values("dollar_effect", ascending=False)
    down = steps[steps["dollar_effect"] < 0].sort_values("dollar_effect")
    return [fmt(r) for _, r in up.head(top).iterrows()], \
           [fmt(r) for _, r in down.head(top).iterrows()]


# ---------------------------------------------------------------- comparable sales

def comparable_sales(data: pd.DataFrame, details: FlatDetails, months: int = 12,
                     area_tolerance: float = 10.0) -> pd.DataFrame:
    """Real sales of similar flats (same town and flat type, similar size) in recent months.

    Closest matches first. The gap adds up the differences in size (10 sqm = 1), lease start
    (10 years = 1), storey (10 floors = 1), how long ago the sale was (12 months = 1) and
    whether the flat model differs (1).
    Context only: these sales are not used to make the estimate.
    """
    end = data["month"].max()
    start = end - pd.DateOffset(months=months - 1)
    d = data[(data["month"] >= start) & (data["town"] == details.town)
             & (data["flat_type"] == details.flat_type)
             & (data["floor_area_sqm"].sub(details.floor_area_sqm).abs() <= area_tolerance)]
    cols = ["month", "block", "street_name", "storey_range", "floor_area_sqm", "flat_model",
            "lease_commence_year", "resale_price"]
    storey = d["storey_range"].astype(str).map(
        lambda s: sum(parse_storey_range(s)) / 2).astype(float)
    months_ago = (end.year - d["month"].dt.year) * 12 + end.month - d["month"].dt.month
    gap = (d["floor_area_sqm"].sub(details.floor_area_sqm).abs() / 10
           + d["lease_commence_year"].sub(details.lease_commence_year).abs() / 10
           + storey.sub((details.storey_lower + details.storey_upper) / 2).abs() / 10
           + months_ago / 12 + (d["flat_model"].astype(str) != details.flat_model))
    order = gap.astype(float).sort_values(kind="stable").index
    return d.loc[order, cols].reset_index(drop=True)


CLOSEST = 15  # similar sales shown under an estimate


def compare_with_sales(price: float, sales: pd.DataFrame) -> str:
    """One sentence placing the estimate among similar sales ('' when there are too few)."""
    if len(sales) < 5:
        return ""
    prices = sales["resale_price"].astype(float)
    pct = (price / prices.median() - 1) * 100
    where = "about the same as" if abs(pct) < 0.5 else \
        f"{abs(pct):.1f}% {'above' if pct > 0 else 'below'}"
    return (f"The estimate is {where} their median price of ${prices.median():,.0f}. "
            f"{int((prices <= price).sum())} of the {len(prices)} sold at or below it.")
