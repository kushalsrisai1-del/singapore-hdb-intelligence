"""Controlled experiment: the selected model without `remaining_lease_years`.

Usage:
    python -m hdb.experiment_remaining_lease      # about 3-4 minutes

Rules (agreed after Milestone 5):
- The Milestone 4 model and its results are not touched. Outputs go to
  reports/experiments/no_remaining_lease/ and models/experimental/.
- Same training period (2017-2024), same settings, same random seed. The ONLY difference is
  the removed input.
- Evaluation uses 2025 validation and earlier years only. The 2026 test data is never loaded
  into training or evaluation here (guarded by `assert_no_test_rows`).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd

from hdb import config, eda
from hdb import evaluate as E
from hdb import features as F
from hdb.logging_utils import setup_logging
from hdb.models import build_model

log = logging.getLogger("hdb.experiment_remaining_lease")

OUT = config.REPORTS_DIR / "experiments" / "no_remaining_lease"
MODEL_OUT = config.PROJECT_ROOT / "models" / "experimental"
REMOVED = "remaining_lease_years"
M4_VALIDATION_MAE = 28759.618  # reports/ml/model_comparison.csv, gradient boosting
BACKTEST_YEARS = range(2019, F.VALIDATION_YEAR + 1)  # 2019-2025, never 2026
N_BOOTSTRAP = 2000
SEED = 0


def selected_setup() -> dict:
    cfg = json.loads((config.REPORTS_DIR / "ml" / "training_config.json").read_text("utf-8"))
    return cfg["chosen_setups"]["gradient_boosting"]


def experiment_features(original: list[str]) -> list[str]:
    if REMOVED not in original:
        raise ValueError(f"{REMOVED} is not in the original inputs")
    return [f for f in original if f != REMOVED]


def assert_no_test_rows(*frames: pd.DataFrame) -> None:
    for f in frames:
        if (f["year"] >= F.TEST_YEAR).any():
            raise RuntimeError("2026 test data must not be used in this experiment")


def fit(train: pd.DataFrame, features: list[str]):
    s = selected_setup()
    assert_no_test_rows(train)
    model = build_model("gradient_boosting", features, s["index_col"], **s["params"])
    return model.fit(train, train[F.TARGET])


def paired_bootstrap(y, pred_a, pred_b, n: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Confidence interval for MAE(b) - MAE(a), resampling the same sales for both."""
    y, pa, pb = (np.asarray(v, dtype=float) for v in (y, pred_a, pred_b))
    diff = np.abs(pb - y) - np.abs(pa - y)  # per-sale change in absolute error
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    boot = diff[idx].mean(axis=1)
    return {"mae_change": float(diff.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
            "share_of_sales_improved": float(np.mean(diff < 0)),
            "share_of_sales_worse": float(np.mean(diff > 0))}


def main() -> int:
    setup_logging()
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    data = F.prepare_model_data(eda.load_resale(), eda.load_price_index())
    data = data[data["year"] < F.TEST_YEAR].reset_index(drop=True)  # drop 2026 entirely
    assert_no_test_rows(data)
    train = data[data["year"].between(*F.TRAIN_YEARS)]
    valid = data[data["year"] == F.VALIDATION_YEAR]

    original = selected_setup()["features"]
    reduced = experiment_features(original)
    log.info("Original inputs: %s", original)
    log.info("Experimental inputs: %s", reduced)

    # 1. 2025 validation ------------------------------------------------------------------
    m_orig = fit(train, original)
    m_red = fit(train, reduced)
    p_orig, p_red = m_orig.predict(valid), m_red.predict(valid)
    met_orig = E.regression_metrics(valid[F.TARGET], p_orig)
    met_red = E.regression_metrics(valid[F.TARGET], p_red)
    if abs(met_orig["mae"] - M4_VALIDATION_MAE) > 0.01:
        raise RuntimeError(f"Original model does not reproduce Milestone 4: {met_orig['mae']}")
    joblib.dump(m_red, MODEL_OUT / "gradient_boosting_no_remaining_lease_train2017_2024.joblib",
                compress=3)

    comparison = pd.DataFrame([{"model": "original (9 inputs, Milestone 4)", **met_orig},
                               {"model": "experimental (without remaining lease)", **met_red}])
    comparison.to_csv(OUT / "validation_2025_comparison.csv", index=False)
    boot = paired_bootstrap(valid[F.TARGET], p_orig, p_red)

    # 2. Breakdown on 2025: does any group get worse? ---------------------------------------
    v = valid[["month", "town", "flat_type", "flat_model", "lease_commence_year",
               "remaining_lease_years", F.TARGET]].copy()
    v["pred_original"], v["pred_experimental"] = p_orig, p_red
    v["lease_band"] = pd.cut(v["remaining_lease_years"], [0, 50, 60, 70, 80, 90, 100],
                             labels=["<50", "50-60", "60-70", "70-80", "80-90", "90+"],
                             right=False).astype(str)
    v["m"] = v["month"].dt.strftime("%Y-%m")
    groups = []
    for by in ["flat_type", "town", "lease_band", "m"]:
        a = E.grouped_metrics(v.rename(columns={"pred_original": "predicted_price"}), by)
        b = E.grouped_metrics(v.rename(columns={"pred_experimental": "predicted_price"}), by)
        g = a[[by, "rows", "mae", "median_ape_pct"]].merge(
            b[[by, "mae", "median_ape_pct"]], on=by, suffixes=("_original", "_experimental"))
        g["mae_change_pct"] = (g["mae_experimental"] / g["mae_original"] - 1) * 100
        groups.append(g.rename(columns={by: "group"}).assign(group_type=by))
    by_group = pd.concat(groups, ignore_index=True)
    by_group.to_csv(OUT / "validation_2025_by_group.csv", index=False)
    v.drop(columns="m").to_parquet(OUT / "predictions_validation_2025.parquet", index=False)

    pred_change = (p_red / p_orig - 1) * 100
    change_stats = {"median_abs_pct": float(np.median(np.abs(pred_change))),
                    "p95_abs_pct": float(np.percentile(np.abs(pred_change), 95)),
                    "max_abs_pct": float(np.max(np.abs(pred_change)))}

    # 3. Individual years (expanding window, each year validated on unseen data) ------------
    rows = []
    for year in BACKTEST_YEARS:
        tr, te = data[data["year"] < year], data[data["year"] == year]
        for name, feats in [("original", original), ("experimental", reduced)]:
            pred = fit(tr, feats).predict(te)
            rows.append({"validation_year": year, "model": name,
                         **E.regression_metrics(te[F.TARGET], pred)})
        log.info("Year %d done", year)
    years = pd.DataFrame(rows)
    years.to_csv(OUT / "backtest_2019_2025.csv", index=False)
    wide = years.pivot(index="validation_year", columns="model", values="mae")
    wide["change_pct"] = (wide["experimental"] / wide["original"] - 1) * 100

    summary = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "removed_input": REMOVED,
        "original_inputs": original, "experimental_inputs": reduced,
        "settings": selected_setup()["params"], "index_col": selected_setup()["index_col"],
        "training_period": "2017-2024", "validation": "2025",
        "test_2026_used": False,
        "original_reproduces_milestone4": True,
        "validation_2025": {"original": met_orig, "experimental": met_red,
                            "paired_bootstrap_mae_change": boot,
                            "prediction_change_pct": change_stats},
        "years_better": int((wide["change_pct"] < 0).sum()),
        "years_total": int(len(wide)),
        "average_mae_change_pct_2019_2025": float(wide["change_pct"].mean()),
        "runtime_minutes": round((time.perf_counter() - started) / 60, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("2025 MAE: original %.0f, experimental %.0f (%+.2f%%)", met_orig["mae"],
             met_red["mae"], (met_red["mae"] / met_orig["mae"] - 1) * 100)
    log.info("Years better: %d of %d", summary["years_better"], summary["years_total"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
