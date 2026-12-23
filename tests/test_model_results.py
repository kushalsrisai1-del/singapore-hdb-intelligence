"""The Model evaluation page must show the published numbers of the current 8-input model."""

import json

import numpy as np
import pandas as pd
import pytest

from hdb import config, model_results
from hdb import evaluate as E

R = config.REPORTS_DIR
pytestmark = pytest.mark.skipif(not (R / "selected_model" / "metadata.json").exists(),
                                reason="selected model results not built")
METRICS = ["rows", "mae", "rmse", "r2", "mape_pct", "median_ape_pct", "within_10pct",
           "mean_error"]


@pytest.fixture(scope="module")
def saved():
    return model_results.load_results()


@pytest.mark.parametrize("split", [model_results.VALIDATION, model_results.TEST])
def test_every_model_recalculates_to_its_published_metrics(saved, split):
    table = saved["comparison"]
    table = table[table["split"] == split].set_index("model")
    assert len(table) == 5
    for name, row in table.iterrows():
        got = E.regression_metrics(saved[split]["resale_price"], saved[split][name])
        assert [got[k] for k in METRICS] == pytest.approx([row[k] for k in METRICS]), name


def test_current_model_matches_selected_model_report(saved):
    published = json.loads(
        (R / "selected_model" / "test_2026_metrics.json").read_text("utf-8"))
    table = saved["comparison"].set_index(["split", "model"])
    row = table.loc[(model_results.TEST, model_results.CURRENT)]
    assert row["mae"] == pytest.approx(published["selected_8_inputs"]["mae"])
    big = model_results.largest_errors(saved[model_results.TEST], model_results.CURRENT)
    assert len(big["large"]) == published["errors_over_20pct"]["selected_8_inputs"]


def test_large_error_tables_use_the_same_method_as_training(saved):
    got = model_results.largest_errors(saved[model_results.TEST], model_results.EARLIER)
    for key in ("share_town", "share_flat_model"):
        old = pd.read_csv(R / "ml" / f"test_errors_large_error_{key}.csv", index_col=0)
        assert set(got[key].index.astype(str)) == set(old.index)
        np.testing.assert_allclose(got[key].loc[old.index].to_numpy(), old.to_numpy())


def test_yearly_results_cover_2019_to_2026_and_test_uses_complete_months(saved):
    years = saved["backtest"]
    current = years[years["model"] == model_results.CURRENT]
    assert sorted(current["test_year"]) == list(range(2019, 2027))
    assert current["train_years"].notna().all()
    months = saved[model_results.TEST]["month"].dt.strftime("%Y-%m")
    assert sorted(months.unique()) == [f"2026-{m:02d}" for m in range(1, 12)]


def test_loading_refuses_predictions_for_different_sales(saved):
    base = saved[model_results.TEST]
    shuffled = base.iloc[::-1].reset_index(drop=True).assign(p=1.0)
    with pytest.raises(ValueError, match="not for the same sales"):
        model_results._add_current(base, shuffled, "p", "test")


def test_new_bedok_flats_statement_matches_saved_predictions():
    """Behind the app's wording: typically about 16% too low, over a third above 20%."""
    d = pd.read_parquet(R / "selected_model" / "predictions_test_2026.parquet")
    d = d[(d["town"].astype(str) == "BEDOK") & (d["lease_commence_year"] == 2022)]
    error = (d["pred_selected_8_inputs"] / d["resale_price"] - 1) * 100
    assert error.median() == pytest.approx(-16, abs=0.6)
    assert (error < -20).mean() > 1 / 3
