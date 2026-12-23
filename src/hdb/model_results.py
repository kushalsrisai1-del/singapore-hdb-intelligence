"""Saved results for the Model evaluation page: the Milestone 4 models plus the current model.

Nothing is trained or predicted here. The current 8-input model's predictions were saved when it
was selected (2025 validation in the remaining-lease experiment, 2026 test in
`reports/selected_model`). They cover the same sales, in the same order, as the Milestone 4
predictions, so they can be added as one more column. Loading fails if that is ever not true.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from hdb import config
from hdb import evaluate as E

CURRENT = "gradient_boosting_8_inputs"
EARLIER = "gradient_boosting"  # Milestone 4, 9 inputs
VALIDATION, TEST = "validation_2025", "test_2026_jan_nov"
_SALE_COLUMNS = ["month", "town", "flat_type", "flat_model", "remaining_lease_years",
                 "resale_price"]


def _add_current(base: pd.DataFrame, saved: pd.DataFrame, column: str, name: str
                 ) -> pd.DataFrame:
    same = len(base) == len(saved) and all(
        (base[c].astype(str).to_numpy() == saved[c].astype(str).to_numpy()).all()
        for c in _SALE_COLUMNS)
    if not same:
        raise ValueError(f"{name}: the 8-input predictions are not for the same sales as the "
                         "Milestone 4 predictions")
    return base.assign(**{CURRENT: saved[column].to_numpy()})


def load_results(reports: Path | None = None) -> dict[str, Any]:
    """Comparison table, yearly backtest and per-sale predictions, current model included."""
    r = reports or config.REPORTS_DIR
    ml, exp, sel = r / "ml", r / "experiments" / "no_remaining_lease", r / "selected_model"
    val = _add_current(pd.read_parquet(ml / "predictions_validation_2025.parquet"),
                       pd.read_parquet(exp / "predictions_validation_2025.parquet"),
                       "pred_experimental", "validation 2025")
    test = _add_current(pd.read_parquet(ml / "predictions_test_2026.parquet"),
                        pd.read_parquet(sel / "predictions_test_2026.parquet"),
                        "pred_selected_8_inputs", "test 2026")

    comparison = pd.read_csv(ml / "model_comparison.csv")
    published = pd.read_csv(exp / "validation_2025_comparison.csv")
    val_row = published[published["model"].str.startswith("experimental")].iloc[0]
    test_row = json.loads((sel / "test_2026_metrics.json").read_text("utf-8"))[
        "selected_8_inputs"]
    new = []
    for split, metrics in ((VALIDATION, val_row.to_dict()), (TEST, test_row)):
        earlier = comparison[(comparison["split"] == split) & (comparison["model"] == EARLIER)]
        new.append({**metrics, "split": split, "model": CURRENT,
                    "setup": f"{earlier.iloc[0]['setup']}; without remaining lease"})
    comparison = pd.concat([comparison, pd.DataFrame(new)[
        [c for c in comparison.columns if c in new[0]]]], ignore_index=True)

    backtest = pd.read_csv(ml / "backtest_by_year.csv")
    years = pd.read_csv(exp / "backtest_2019_2025.csv")
    years = years[years["model"] == "experimental"].rename(
        columns={"validation_year": "test_year"})
    years = pd.concat([years, pd.DataFrame([{"test_year": 2026, **test_row}])],
                      ignore_index=True).assign(model=CURRENT)
    train_years = backtest[backtest["model"] == EARLIER].set_index("test_year")["train_years"]
    years["train_years"] = years["test_year"].map(train_years)
    backtest = pd.concat([backtest, years[[c for c in backtest.columns if c in years]]],
                         ignore_index=True)
    return {"comparison": comparison, "backtest": backtest, VALIDATION: val, TEST: test}


def largest_errors(predictions: pd.DataFrame, model: str) -> dict[str, pd.DataFrame]:
    """Sales off by more than 20% and the groups they come from (same method as training)."""
    d = E.add_errors(predictions.rename(columns={model: "predicted_price"}))
    big = E.large_errors(d, 20.0)
    return {"large": big, "share_flat_model": E.share_by(big, d, "flat_model"),
            "share_town": E.share_by(big, d, "town")}
