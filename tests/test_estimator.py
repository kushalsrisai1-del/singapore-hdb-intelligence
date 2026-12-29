"""Tests for the price estimator logic (validation, warnings, range, explanation, accuracy)."""

import numpy as np
import pandas as pd
import pytest

from hdb import estimator as ES
from hdb import selection
from hdb.predict import FlatDetails

HAS_MODEL = selection.METADATA_PATH.exists() and ES.VALIDATION_PREDICTIONS.exists()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="selected model not built")


def details(**kw):
    base = dict(town="TAMPINES", flat_type="4 ROOM", flat_model="MODEL A", floor_area_sqm=93.0,
                storey_lower=7, storey_upper=9, lease_commence_year=1995,
                sale_month=pd.Timestamp("2026-11-01"))
    return FlatDetails(**{**base, **kw})


@pytest.fixture
def opts():
    area = pd.DataFrame({"p5": [84.0, 59.0], "median": [93.0, 67.0], "p95": [106.0, 81.0]},
                        index=["4 ROOM", "3 ROOM"])
    return ES.FormOptions(
        towns=["TAMPINES", "BEDOK"], flat_types=["3 ROOM", "4 ROOM"],
        models_by_type={"4 ROOM": ["MODEL A", "TERRACE"], "3 ROOM": ["IMPROVED"]},
        combo_counts={("4 ROOM", "MODEL A"): 5000, ("4 ROOM", "TERRACE"): 7,
                      ("3 ROOM", "IMPROVED"): 3000},
        storey_ranges=["01 TO 03", "07 TO 09"], area_stats=area,
        lease_median={"4 ROOM": 2000}, max_lease_in_training=2021,
        latest_month=pd.Timestamp("2026-11-01"))


# ---------------------------------------------------------------- unit tests

def test_remaining_lease_for_display():
    # Lease from mid-1995, sale Jan 2026 -> 30.5 years used -> 68.5 left
    assert ES.remaining_lease_years(1995, pd.Timestamp("2026-01-01")) == pytest.approx(68.5)


def test_parse_storey_range():
    assert ES.parse_storey_range("07 TO 09") == (7, 9)
    with pytest.raises(ValueError):
        ES.parse_storey_range("7-9")


def test_likely_range_formula():
    lo, hi = ES.likely_range(100.0, {"low": -0.10, "high": 0.05})
    assert lo == pytest.approx(100 / 1.05) and hi == pytest.approx(100 / 0.90)


def test_error_quantiles_from_validation_file(tmp_path):
    rel = np.linspace(-0.2, 0.2, 401)  # relative errors
    actual = np.full(401, 500_000.0)
    pd.DataFrame({"resale_price": actual, "pred_experimental": actual * (1 + rel)}).to_parquet(
        tmp_path / "v.parquet")
    q = ES.error_quantiles(tmp_path / "v.parquet", coverage=0.8)
    assert q["low"] == pytest.approx(-0.16) and q["high"] == pytest.approx(0.16)
    assert q["within_10pct"] == pytest.approx(0.5, abs=0.005)  # about half within ±10%


def test_no_warnings_for_ordinary_flat(opts):
    assert ES.input_warnings(details(), opts) == []


def test_new_flat_warning(opts):
    w = ES.input_warnings(details(lease_commence_year=2023), opts)
    assert len(w) == 1 and "The newest flats our estimator learned from" in w[0] and "2021" in w[0]


def test_rare_and_unseen_combination_warnings(opts):
    assert "Only 7" in ES.input_warnings(details(flat_model="TERRACE"), opts)[0]
    assert "No 4 room" in ES.input_warnings(details(flat_model="DBSS"), opts)[0]


def test_unusual_floor_area_warning(opts):
    assert "unusual" in ES.input_warnings(details(floor_area_sqm=60), opts)[0]


def test_factor_sentences_order_and_split():
    steps = pd.DataFrame({
        "feature": ["time_index", "town", "lease_commence_year", "storey_mid"],
        "label": ["Sale date", "Town", "Lease start year", "Storey"],
        "pct_effect": [25.0, 5.0, -4.0, -1.0],
        "dollar_effect": [120000.0, 30000.0, -25000.0, -6000.0]})
    up, down = ES.factor_sentences(steps, details(), top=2)
    assert up[0].startswith("Sale date") and "Nov 2026" in up[0]
    assert down[0].startswith("Lease start year") and len(down) == 2


def test_comparable_sales_filters():
    data = pd.DataFrame({
        "month": pd.to_datetime(["2026-11-01", "2026-10-01", "2024-01-01", "2026-11-01"]),
        "town": ["TAMPINES", "TAMPINES", "TAMPINES", "BEDOK"],
        "flat_type": ["4 ROOM"] * 4, "floor_area_sqm": [95.0, 120.0, 93.0, 93.0],
        "block": ["1", "2", "3", "4"], "street_name": ["S"] * 4,
        "storey_range": ["07 TO 09"] * 4, "flat_model": ["MODEL A"] * 4,
        "lease_commence_year": [1995] * 4, "resale_price": [600000.0] * 4})
    comps = ES.comparable_sales(data, details())
    assert comps["block"].tolist() == ["1"]  # same town, similar size, last 12 months


def test_comparable_sales_puts_the_closest_match_first():
    n = 5
    data = pd.DataFrame({
        "month": pd.to_datetime(["2026-11-01", "2026-09-01", "2026-11-01", "2026-11-01",
                                 "2026-11-01"]),
        "town": ["TAMPINES"] * n, "flat_type": ["4 ROOM"] * n,
        "floor_area_sqm": [93.0, 93.0, 101.0, 93.0, 93.0],
        "block": ["new", "same", "big", "high", "other model"],
        "street_name": ["S"] * n, "storey_range": ["07 TO 09"] * 3 + ["37 TO 39", "07 TO 09"],
        "flat_model": ["MODEL A"] * 4 + ["DBSS"],
        "lease_commence_year": [2015, 1995, 1995, 1995, 1995],
        "resale_price": [600000.0] * n})
    comps = ES.comparable_sales(data, details())
    assert comps["block"].tolist() == ["same", "big", "other model", "new", "high"]


def test_estimate_is_placed_among_similar_sales():
    sales = pd.DataFrame({"resale_price": [500_000.0, 550_000, 600_000, 650_000, 700_000]})
    text = ES.compare_with_sales(660_000, sales)
    assert "10.0% above their median price of $600,000" in text and "4 of the 5" in text
    assert "about the same as" in ES.compare_with_sales(601_000, sales)
    assert ES.compare_with_sales(660_000, sales.head(4)) == ""  # too few to compare


# ---------------------------------------------------------------- with the selected model

@pytest.fixture(scope="module")
def real():
    from hdb import eda
    from hdb import explain as X
    from hdb import features as F
    model, meta = selection.load_selected()
    rpi = eda.load_price_index()
    data = F.prepare_model_data(eda.load_resale(), rpi)
    explainer = X.ModelExplainer(model, pd.read_parquet(
        selection.config.REPORTS_DIR / "xai" / "background.parquet"))
    return model, meta, rpi, data, explainer, ES.form_options(data, meta), ES.error_quantiles()


@needs_model
def test_estimate_matches_model_and_explanation_adds_up(real):
    model, meta, rpi, data, explainer, opts, q = real
    est = ES.estimate(model, explainer, details(), rpi, meta, opts, q)
    assert est.price == pytest.approx(float(model.predict(est.model_input.frame)[0]))
    assert est.range_low < est.price < est.range_high
    assert est.base_price + est.steps["dollar_effect"].sum() == pytest.approx(est.price)
    assert est.additivity_error < 1e-8
    assert list(est.model_input.frame.columns) == meta["input_features"]


@needs_model
def test_estimates_reproduce_saved_2026_test_predictions(real):
    """Accuracy check: the interface gives exactly the selected model's saved predictions."""
    model, meta, rpi, data, _explainer, opts, q = real
    preds = pd.read_parquet(selection.SELECTED_DIR / "predictions_test_2026.parquet")
    for _, r in preds.sample(30, random_state=3).iterrows():
        lo, hi = ES.parse_storey_range(r["storey_range"])
        d = FlatDetails(r["town"], r["flat_type"], r["flat_model"], r["floor_area_sqm"], lo, hi,
                        int(r["lease_commence_year"]), r["month"])
        est = ES.estimate(model, None, d, rpi, meta, opts, q)
        assert est.price == pytest.approx(r["pred_selected_8_inputs"], rel=1e-9)


@needs_model
def test_invalid_inputs_raise_clear_errors(real):
    model, meta, rpi, data, explainer, opts, q = real
    with pytest.raises(ValueError, match="year the lease began"):
        ES.estimate(model, explainer, details(lease_commence_year=2027), rpi, meta, opts, q)
    with pytest.raises(ValueError, match="Unknown town"):
        ES.estimate(model, explainer, details(town="NOWHERE"), rpi, meta, opts, q)


@needs_model
def test_form_options_from_training_period(real):
    *_, opts, q = real
    assert "MODEL A" in opts.models_by_type["4 ROOM"]
    assert opts.models_by_type["1 ROOM"] == ["IMPROVED"]
    assert opts.max_lease_in_training == 2021
    assert q["rows"] == 25084  # 2025 validation, not the 2026 test
