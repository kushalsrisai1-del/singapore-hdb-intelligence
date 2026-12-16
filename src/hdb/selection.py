"""The selected price model: build it, test it once on 2026, and load it.

Decision (approved after Milestone 5): the selected model is Gradient Boosting with the
Milestone 4 settings and 8 inputs (remaining lease removed). See
docs/experiment_remaining_lease.md and docs/model_selection.md.

Usage:
    python -m hdb.selection        # retrain on 2017-2025 and run the 2026 test ONCE

The Milestone 4 model (models/gradient_boosting.joblib) and its results (reports/ml/) are
not modified. The 2026 test runs only once: if a test result already exists, the script
stops instead of testing again.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from hdb import config, eda
from hdb import evaluate as E
from hdb import features as F
from hdb.experiment_remaining_lease import paired_bootstrap
from hdb.logging_utils import setup_logging
from hdb.models import build_model

log = logging.getLogger("hdb.selection")

SELECTED_DIR = config.REPORTS_DIR / "selected_model"
METADATA_PATH = SELECTED_DIR / "metadata.json"
TEST_RESULT_PATH = SELECTED_DIR / "test_2026_metrics.json"
MODEL_PATH = config.PROJECT_ROOT / "models" / "selected" / "gradient_boosting_8_inputs.joblib"
M4_MODEL_PATH = config.PROJECT_ROOT / "models" / "gradient_boosting.joblib"

REMOVED_INPUT = "remaining_lease_years"
EXPERIMENT_VALIDATION_MAE = 27975.7596  # reports/experiments/no_remaining_lease/summary.json


def m4_setup() -> dict[str, Any]:
    cfg = json.loads((config.REPORTS_DIR / "ml" / "training_config.json").read_text("utf-8"))
    return cfg["chosen_setups"]["gradient_boosting"]


def selected_features() -> list[str]:
    return [f for f in m4_setup()["features"] if f != REMOVED_INPUT]


def encoded_feature_order(model) -> list[str]:
    """Column order inside the fitted pipeline (categorical first, then numeric)."""
    prep = model.regressor_.named_steps["prep"]
    return [c for name, _t, cols in prep.transformers_ if name != "remainder" for c in cols]


def model_categories(model) -> dict[str, list[str]]:
    """Category values the model learned (valid choices for the prediction form)."""
    prep = model.regressor_.named_steps["prep"]
    cols = dict((name, cols) for name, _t, cols in prep.transformers_)["cat"]
    encoder = prep.named_transformers_["cat"]
    return {c: [str(v) for v in cats] for c, cats in zip(cols, encoder.categories_, strict=True)}


def load_metadata(path: Path = METADATA_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m hdb.selection` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_selected(metadata_path: Path = METADATA_PATH):
    """Load the selected model and check it matches its metadata. Returns (model, metadata)."""
    meta = load_metadata(metadata_path)
    # joblib files can run code when loaded: only ever load from the project's models folder.
    models_dir = (config.PROJECT_ROOT / "models").resolve()
    path = (config.PROJECT_ROOT / meta["model_file"]).resolve()
    if models_dir not in path.parents:
        raise RuntimeError(f"Refusing to load a model outside {models_dir}: {path}")
    model = joblib.load(path)
    order = encoded_feature_order(model)
    if order != meta["encoded_feature_order"]:
        raise RuntimeError(f"Model inputs {order} do not match metadata "
                           f"{meta['encoded_feature_order']}")
    return model, meta


def _group_comparison(d: pd.DataFrame, by: str) -> pd.DataFrame:
    a = E.grouped_metrics(d.rename(columns={"pred_m4_9_inputs": "predicted_price"}), by)
    b = E.grouped_metrics(d.rename(columns={"pred_selected_8_inputs": "predicted_price"}), by)
    keep = ["rows", "mae", "median_ape_pct", "within_10pct", "mean_error"]
    g = a[[by, *keep]].merge(b[[by, *keep[1:]]], on=by, suffixes=("_m4", "_selected"))
    g["mae_change_pct"] = (g["mae_selected"] / g["mae_m4"] - 1) * 100
    return g.rename(columns={by: "group"}).assign(group_type=by)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    if TEST_RESULT_PATH.exists():
        log.error("The 2026 test has already been run (%s). It is run only once; "
                  "not running it again.", TEST_RESULT_PATH)
        return 1
    SELECTED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    data = F.prepare_model_data(eda.load_resale(), eda.load_price_index())
    parts = F.split(data)
    train_full = pd.concat([parts["train"], parts["validation"]], ignore_index=True)
    test = parts["test"]
    setup = m4_setup()
    feats = selected_features()

    # Sanity check before touching the test: the 2017-2024 version reproduces the experiment.
    val_model = build_model("gradient_boosting", feats, setup["index_col"], **setup["params"])
    val_model.fit(parts["train"], parts["train"][F.TARGET])
    val_mae = E.regression_metrics(parts["validation"][F.TARGET],
                                   val_model.predict(parts["validation"]))["mae"]
    if abs(val_mae - EXPERIMENT_VALIDATION_MAE) > 0.01:
        raise RuntimeError(f"Validation MAE {val_mae} does not reproduce the experiment")

    # Final model: 2017-2025, same method as Milestone 4.
    model = build_model("gradient_boosting", feats, setup["index_col"], **setup["params"])
    model.fit(train_full, train_full[F.TARGET])
    joblib.dump(model, MODEL_PATH, compress=3)

    # The one-time 2026 test.
    pred = model.predict(test)
    m4_pred_file = pd.read_parquet(config.REPORTS_DIR / "ml" / "predictions_test_2026.parquet")
    if not (np.array_equal(m4_pred_file["resale_price"].to_numpy(), test[F.TARGET].to_numpy())
            and np.array_equal(m4_pred_file["month"].to_numpy(), test["month"].to_numpy())):
        raise RuntimeError("Test rows do not line up with the saved Milestone 4 predictions")
    m4_pred = m4_pred_file["gradient_boosting"].to_numpy()  # historical, not recomputed
    met_new = E.regression_metrics(test[F.TARGET], pred)
    met_m4 = E.regression_metrics(test[F.TARGET], m4_pred)
    boot = paired_bootstrap(test[F.TARGET], m4_pred, pred)

    d = test[["month", "town", "flat_type", "flat_model", "lease_commence_year",
              "remaining_lease_years", "floor_area_sqm", "storey_range", F.TARGET]].copy()
    d["pred_m4_9_inputs"], d["pred_selected_8_inputs"] = m4_pred, pred
    d["lease_band"] = pd.cut(d["remaining_lease_years"], [0, 50, 60, 70, 80, 90, 100],
                             labels=["<50", "50-60", "60-70", "70-80", "80-90", "90+"],
                             right=False).astype(str)
    d["lease_start_group"] = np.where(d["lease_commence_year"] > 2021,
                                      "after 2021 (beyond training data)", "2021 or earlier")
    d["m"] = d["month"].dt.strftime("%Y-%m")
    groups = pd.concat([_group_comparison(d, by) for by in
                        ["flat_type", "town", "flat_model", "lease_band", "lease_start_group",
                         "m"]], ignore_index=True)
    groups.to_csv(SELECTED_DIR / "test_2026_by_group.csv", index=False)
    d.drop(columns="m").to_parquet(SELECTED_DIR / "predictions_test_2026.parquet", index=False)

    for name, m in [("big_errors_m4", m4_pred), ("big_errors_selected", pred)]:
        d[name] = np.abs(m / d[F.TARGET] - 1) > 0.20
    large = {"m4_9_inputs": int(d["big_errors_m4"].sum()),
             "selected_8_inputs": int(d["big_errors_selected"].sum())}

    result = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "test": "2026 Jan-Nov (December partial month excluded)", "rows": len(test),
        "selected_8_inputs": met_new,
        "m4_9_inputs_historical": met_m4,
        "m4_reported_mae_check": float(pd.read_csv(config.REPORTS_DIR / "ml" /
                                                   "model_comparison.csv")
                                       .query("split == 'test_2026_jan_nov' and "
                                              "model == 'gradient_boosting'")["mae"].iloc[0]),
        "paired_bootstrap_mae_change": boot,
        "errors_over_20pct": large,
    }
    TEST_RESULT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    meta = {
        "name": "Gradient Boosting, 8 inputs (remaining lease removed)",
        "selected_on": datetime.now(UTC).date().isoformat(),
        "replaces": "Milestone 4 Gradient Boosting, 9 inputs (models/gradient_boosting.joblib, "
                    "kept for comparison)",
        "decision_record": "docs/model_selection.md",
        "model_file": MODEL_PATH.relative_to(config.PROJECT_ROOT).as_posix(),
        "input_features": feats,
        "encoded_feature_order": encoded_feature_order(model),
        "categorical_inputs": [f for f in feats if f in F.CATEGORICAL],
        "categories": model_categories(model),
        "target": "log(resale_price); model.predict returns SGD",
        "index_col": setup["index_col"],
        "params": setup["params"],
        "training_period": "2017-01 to 2025-12", "training_rows": len(train_full),
        "validation_2025_mae_trained_2017_2024": val_mae,
        "lease_commence_year_range_in_training": [int(train_full["lease_commence_year"].min()),
                                                  int(train_full["lease_commence_year"].max())],
        "random_state": 42,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "data_sha256": {k: v.get("sha256") for k, v in manifest.items()},
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("2026 test: selected MAE %.0f vs M4 %.0f (%+.2f%%)", met_new["mae"], met_m4["mae"],
             (met_new["mae"] / met_m4["mae"] - 1) * 100)
    log.info("Done in %.1f minutes", (time.perf_counter() - started) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
