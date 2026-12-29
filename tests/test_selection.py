"""Tests for the selected model, its metadata, the one-time test guard and the prediction form.

Tests that need the trained model are skipped when it has not been built.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from hdb import config, predict, selection

HAS_SELECTED = selection.METADATA_PATH.exists()
needs_model = pytest.mark.skipif(not HAS_SELECTED, reason="selected model not built")

EIGHT = ["town", "flat_type", "floor_area_sqm", "storey_mid", "flat_model",
         "lease_commence_year", "time_index", "rpi_lag1"]


# ---------------------------------------------------------------- unit tests (no model)

@pytest.fixture
def rpi():
    q = pd.period_range("2016Q1", "2026Q3", freq="Q")
    return pd.DataFrame({"year": q.year, "quarter": q.quarter,
                         "rpi": np.linspace(130, 202.5, len(q))})


@pytest.fixture
def meta():
    return {"input_features": EIGHT,
            "categories": {"town": ["TAMPINES", "BEDOK"], "flat_type": ["4 ROOM"],
                           "flat_model": ["MODEL A"]},
            "lease_commence_year_range_in_training": [1966, 2021]}


def details(**kw):
    base = dict(town="TAMPINES", flat_type="4 ROOM", flat_model="MODEL A", floor_area_sqm=93,
                storey_lower=7, storey_upper=9, lease_commence_year=1995,
                sale_month=pd.Timestamp("2026-11-01"))
    return predict.FlatDetails(**{**base, **kw})


def test_selected_features_drop_only_remaining_lease():
    assert "remaining_lease_years" not in selection.selected_features()
    assert len(selection.selected_features()) == 8


def test_form_builds_inputs_in_model_order(rpi, meta):
    inp = predict.build_model_input(details(), rpi, meta)
    assert list(inp.frame.columns) == EIGHT
    row = inp.frame.iloc[0]
    assert row["storey_mid"] == 8
    assert row["time_index"] == (2026 - 2017) * 12 + 10
    lookup = rpi.set_index(["year", "quarter"])["rpi"]
    assert row["rpi_lag1"] == pytest.approx(lookup[(2026, 3)])  # Nov 2026 -> 2026Q3


def test_index_falls_back_with_note_when_previous_quarter_missing(rpi, meta):
    inp = predict.build_model_input(details(sale_month=pd.Timestamp("2027-01-01")), rpi, meta)
    lookup = rpi.set_index(["year", "quarter"])["rpi"]
    assert inp.frame.iloc[0]["rpi_lag1"] == pytest.approx(lookup[(2026, 3)])
    assert any("July to September 2026. The estimate may miss" in n for n in inp.notes)


def test_index_never_uses_current_quarter(rpi):
    value, quarter, lag = predict.latest_published_index(rpi, pd.Timestamp("2026-08-01"))
    assert quarter == "2026Q2" and lag == 1


def test_new_flat_gets_reliability_note(rpi, meta):
    inp = predict.build_model_input(details(lease_commence_year=2022), rpi, meta)
    assert any("later than any past sale" in n for n in inp.notes)


@pytest.mark.parametrize("kw, msg", [
    (dict(town="ATLANTIS"), "Unknown town"),
    (dict(floor_area_sqm=5), "Size must be"),
    (dict(storey_lower=9, storey_upper=7), "Floor level"),
    (dict(lease_commence_year=2030), "year the lease began"),
    (dict(sale_month=pd.Timestamp("2010-01-01"), lease_commence_year=1990), "January 2017"),
])
def test_invalid_form_values_are_rejected(rpi, meta, kw, msg):
    with pytest.raises(ValueError, match=msg):
        predict.build_model_input(details(**kw), rpi, meta)


# ---------------------------------------------------------------- tests on the saved model

@needs_model
def test_saved_model_matches_metadata_order():
    model, meta = selection.load_selected()
    assert selection.encoded_feature_order(model) == meta["encoded_feature_order"]
    assert set(meta["input_features"]) == set(meta["encoded_feature_order"]) == set(EIGHT)
    assert "remaining_lease_years" not in meta["encoded_feature_order"]


@needs_model
@pytest.mark.skipif(not selection.M4_MODEL_PATH.exists(),
                    reason="Milestone 4 comparison model is local only (not committed)")
def test_milestone4_model_and_results_preserved():
    m4 = joblib.load(selection.M4_MODEL_PATH)
    assert "remaining_lease_years" in selection.encoded_feature_order(m4)
    cmp = pd.read_csv(config.REPORTS_DIR / "ml" / "model_comparison.csv")
    row = cmp.query("split == 'test_2026_jan_nov' and model == 'gradient_boosting'").iloc[0]
    assert row["mae"] == pytest.approx(31677.5858, abs=0.01)


@needs_model
def test_test_is_not_run_twice():
    assert selection.TEST_RESULT_PATH.exists()
    assert selection.main([]) == 1  # refuses: the 2026 test has already been run


@needs_model
def test_column_order_does_not_change_predictions():
    model, meta = selection.load_selected()
    preds = pd.read_parquet(selection.SELECTED_DIR / "predictions_test_2026.parquet")
    from hdb import eda
    from hdb import features as F
    test = F.split(F.prepare_model_data(eda.load_resale(), eda.load_price_index()))["test"]
    sample = test.iloc[:50]
    a = model.predict(sample[meta["input_features"]])
    b = model.predict(sample[meta["input_features"][::-1]])
    assert np.allclose(a, b)
    assert np.allclose(a, preds["pred_selected_8_inputs"].to_numpy()[:50])


@needs_model
def test_prediction_form_reproduces_saved_test_predictions():
    """End to end: user-facing details -> form -> model gives the saved test predictions."""
    from hdb import eda
    model, meta = selection.load_selected()
    rpi = eda.load_price_index()
    preds = pd.read_parquet(selection.SELECTED_DIR / "predictions_test_2026.parquet")
    for _, r in preds.sample(25, random_state=0).iterrows():
        lo, hi = (int(x) for x in r["storey_range"].split(" TO "))
        d = predict.FlatDetails(r["town"], r["flat_type"], r["flat_model"], r["floor_area_sqm"],
                                lo, hi, int(r["lease_commence_year"]), r["month"])
        price, _ = predict.predict_price(model, d, rpi, meta)
        assert price == pytest.approx(r["pred_selected_8_inputs"], rel=1e-9)


@needs_model
def test_metadata_is_valid_json_with_categories():
    meta = json.loads(selection.METADATA_PATH.read_text(encoding="utf-8"))
    assert {"town", "flat_type", "flat_model"} <= set(meta["categories"])
    assert meta["lease_commence_year_range_in_training"][1] == 2021


def test_model_outside_models_folder_is_refused(tmp_path):
    bad = tmp_path / "metadata.json"
    bad.write_text(json.dumps({"model_file": "../outside.joblib",
                               "encoded_feature_order": []}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing to load"):
        selection.load_selected(bad)
