"""Train, compare and evaluate price models (Milestone 4).

Usage:
    python -m hdb.train            # full run (about 10-15 minutes)
    python -m hdb.train --quick    # smaller models, for a fast check

Process (test data is used only in step 6):
1. Feature experiments on 2025 validation (gradient boosting as the reference model).
2. Price-index experiments for each ML model (no index / lagged index as a feature /
   index-adjusted target with lag 1 or 2).
3. Small hyperparameter search for the tree models, on validation.
4. Model comparison on validation; choose the best model by MAE.
5. Year-by-year backtest of the chosen setup (train on all earlier years, test next year).
6. Refit each model's chosen setup on 2017-2025 and test ONCE on 2026 (Jan-Nov).
7. Error analysis and saving of models, metrics, predictions and configuration.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from hdb import config, eda
from hdb import evaluate as E
from hdb import features as F
from hdb.logging_utils import setup_logging
from hdb.models import MODEL_LABELS, build_model

log = logging.getLogger("hdb.train")

ML_REPORTS = config.REPORTS_DIR / "ml"
MODELS_DIR = config.PROJECT_ROOT / "models"

CORE = ["town", "flat_type", "floor_area_sqm", "storey_mid", "remaining_lease_years"]
BASE = CORE + ["flat_model", "lease_commence_year"]
BASE_T = BASE + ["time_index"]


@dataclass
class Setup:
    """One model configuration: which model, which inputs, how the index is used."""
    model: str
    features: list[str]
    index_col: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    def build(self):
        return build_model(self.model, self.features, self.index_col, **self.params)


def fit_predict(setup: Setup, train: pd.DataFrame, target: pd.DataFrame) -> tuple[Any, np.ndarray,
                                                                                    float]:
    t0 = time.perf_counter()
    model = setup.build().fit(train, train[F.TARGET])
    pred = model.predict(target)
    return model, pred, time.perf_counter() - t0


def run_experiment(setups: list[Setup], train: pd.DataFrame, valid: pd.DataFrame,
                   group: str) -> pd.DataFrame:
    rows = []
    for s in setups:
        _, pred, secs = fit_predict(s, train, valid)
        m = E.regression_metrics(valid[F.TARGET], pred)
        rows.append({"experiment": group, "model": s.model, "setup": s.label,
                     "features": "+".join(s.features), "index_target": s.index_col or "none",
                     "params": json.dumps(s.params), **m, "fit_seconds": round(secs, 1)})
        log.info("%-18s %-45s MAE %8.0f  RMSE %8.0f  R2 %.4f", s.model, s.label[:45],
                 m["mae"], m["rmse"], m["r2"])
    return pd.DataFrame(rows)


def feature_experiments(train, valid) -> pd.DataFrame:
    steps = [
        ("core: town, flat type, area, storey, lease left", CORE),
        ("+ flat model", CORE + ["flat_model"]),
        ("+ lease start year", BASE),
        ("+ time index (month number)", BASE_T),
        ("+ lagged price index as input", BASE_T + ["rpi_lag1"]),
    ]
    setups = [Setup("gradient_boosting", f, label=lbl) for lbl, f in steps]
    for drop in BASE_T:
        setups.append(Setup("gradient_boosting", [f for f in BASE_T if f != drop],
                            label=f"all except {drop}"))
    out = run_experiment(setups, train, valid, "features")
    dedup = train[~train["is_exact_duplicate"]]
    extra = run_experiment([Setup("gradient_boosting", BASE_T,
                                  label="time index set, exact duplicates removed")],
                           dedup, valid, "features")
    return pd.concat([out, extra], ignore_index=True)


def index_setups(model: str, params: dict | None = None) -> list[Setup]:
    p = params or {}
    return [
        Setup(model, BASE_T, None, p, "no index (time index only)"),
        Setup(model, BASE_T + ["rpi_lag1"], None, p, "index lag 1 as input"),
        Setup(model, BASE, "rpi_lag1", p, "index-adjusted target, lag 1"),
        Setup(model, BASE, "rpi_lag2", p, "index-adjusted target, lag 2"),
        Setup(model, BASE_T, "rpi_lag1", p, "index-adjusted target lag 1 + time index"),
    ]


def hyperparameter_setups(model: str, features: list[str], index_col: str | None,
                          quick: bool) -> list[Setup]:
    if model == "gradient_boosting":
        grid = [dict(learning_rate=0.08, max_iter=800, max_leaf_nodes=63),
                dict(learning_rate=0.05, max_iter=1500, max_leaf_nodes=63),
                dict(learning_rate=0.08, max_iter=800, max_leaf_nodes=127),
                dict(learning_rate=0.1, max_iter=400, max_leaf_nodes=31)]
    elif model == "random_forest":
        grid = [dict(min_samples_leaf=5, max_features=0.6),
                dict(min_samples_leaf=2, max_features=0.6),
                dict(min_samples_leaf=5, max_features=1.0)]
    else:
        return []
    if quick:
        grid = grid[:1]
    return [Setup(model, features, index_col, g, "tuning " + json.dumps(g)) for g in grid]


def quick_params(model: str, quick: bool) -> dict:
    if not quick:
        return {}
    return {"random_forest": dict(n_estimators=30, max_depth=14),
            "gradient_boosting": dict(max_iter=150)}.get(model, {})


def pick_best(results: pd.DataFrame, setups: list[Setup]) -> Setup:
    """Lowest validation MAE wins (RMSE breaks ties)."""
    order = results.sort_values(["mae", "rmse"]).index[0]
    return setups[order]


def backtest(setup: Setup, data: pd.DataFrame, years: range) -> pd.DataFrame:
    """Expanding window: train on 2017..Y-1, test on Y. Shows performance across years."""
    rows = []
    baseline = Setup("baseline", BASE)
    for y in years:
        tr, te = data[data["year"] < y], data[data["year"] == y]
        for s, name in [(setup, setup.model), (baseline, "baseline")]:
            _, pred, _ = fit_predict(s, tr, te)
            rows.append({"test_year": y, "model": name, "train_years": f"2017-{y - 1}",
                         **E.regression_metrics(te[F.TARGET], pred)})
        log.info("Backtest %d done", y)
    return pd.DataFrame(rows)


def error_analysis(pred: pd.DataFrame, model_col: str) -> dict[str, Any]:
    d = E.add_errors(pred.rename(columns={model_col: "predicted_price"}))
    big = E.large_errors(d, 20.0)
    return {
        "by_town": E.grouped_metrics(d, "town").sort_values("mae", ascending=False),
        "by_flat_type": E.grouped_metrics(d, "flat_type"),
        "by_month": E.grouped_metrics(d.assign(m=d["month"].dt.strftime("%Y-%m")), "m")
        .rename(columns={"m": "month"}),
        "by_flat_model": E.grouped_metrics(d, "flat_model").sort_values("mae", ascending=False),
        "large_errors": big,
        "large_error_share_flat_model": E.share_by(big, d, "flat_model"),
        "large_error_share_town": E.share_by(big, d, "town"),
        "large_error_share_flat_type": E.share_by(big, d, "flat_type"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate HDB price models")
    parser.add_argument("--quick", action="store_true", help="small models for a fast check")
    args = parser.parse_args(argv)
    setup_logging()
    quick = args.quick
    started = time.perf_counter()
    ML_REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data = F.prepare_model_data(eda.load_resale(), eda.load_price_index())
    parts = F.split(data)
    train, valid, test = parts["train"], parts["validation"], parts["test"]
    log.info("Rows: train %d, validation %d, test %d (test months %s to %s)", len(train),
             len(valid), len(test), test["month"].min().strftime("%Y-%m"),
             test["month"].max().strftime("%Y-%m"))

    # 1. Feature experiments -------------------------------------------------------------
    feat = feature_experiments(train, valid)

    # 2 + 3. Index experiments and tuning per model -------------------------------------
    all_results = [feat]
    chosen: dict[str, Setup] = {"baseline": Setup("baseline", BASE, label="baseline")}
    for model in ["linear_regression", "random_forest", "gradient_boosting"]:
        setups = index_setups(model, quick_params(model, quick))
        res = run_experiment(setups, train, valid, "price_index")
        all_results.append(res)
        best = pick_best(res, setups)
        tune = hyperparameter_setups(model, best.features, best.index_col, quick)
        if tune:
            for s in tune:
                s.params = {**quick_params(model, quick), **s.params}
            tres = run_experiment(tune, train, valid, "tuning")
            all_results.append(tres)
            best_t = pick_best(tres, tune)
            best_t.label = f"{best.label}; {best_t.label}"
            best = best_t
        chosen[model] = best

    # 4. Validation comparison (models trained on 2017-2024) ----------------------------
    val_pred = valid[["month", "town", "flat_type", "flat_model", "floor_area_sqm",
                      "storey_range", "remaining_lease_years", F.TARGET]].copy()
    comparison = []
    for name, s in chosen.items():
        _, pred, secs = fit_predict(s, train, valid)
        val_pred[name] = pred
        comparison.append({"split": "validation_2025", "model": name,
                           "label": MODEL_LABELS[name], "setup": s.label or "baseline",
                           **E.regression_metrics(valid[F.TARGET], pred),
                           "fit_seconds": round(secs, 1)})
    val_cmp = pd.DataFrame(comparison)
    best_name = val_cmp[val_cmp["model"] != "baseline"].sort_values(["mae", "rmse"]).iloc[0][
        "model"]
    log.info("Best model on validation: %s", best_name)

    # 5. Backtest across years -------------------------------------------------------------
    bt = backtest(chosen[best_name], data, range(2019, F.TEST_YEAR + 1))

    # 6. Final test: refit on 2017-2025, evaluate once on 2026 ---------------------------
    train_full = pd.concat([train, valid], ignore_index=True)
    test_pred = test[["month", "town", "flat_type", "flat_model", "floor_area_sqm",
                      "storey_range", "remaining_lease_years", F.TARGET]].copy()
    for name, s in chosen.items():
        model, pred, secs = fit_predict(s, train_full, test)
        test_pred[name] = pred
        comparison.append({"split": "test_2026_jan_nov", "model": name,
                           "label": MODEL_LABELS[name], "setup": s.label or "baseline",
                           **E.regression_metrics(test[F.TARGET], pred),
                           "fit_seconds": round(secs, 1)})
        joblib.dump(model, MODELS_DIR / f"{name}.joblib", compress=3)
        log.info("Saved models/%s.joblib", name)
    cmp_df = pd.DataFrame(comparison)

    # 7. Error analysis and outputs ------------------------------------------------------
    analysis = error_analysis(test_pred, best_name)
    for key, table in analysis.items():
        table.to_csv(ML_REPORTS / f"test_errors_{key}.csv",
                     index=key.startswith("large_error_share"))
    per_model_group = []
    for name in chosen:
        d = test_pred.rename(columns={name: "predicted_price"})
        for by in ["town", "flat_type"]:
            g = E.grouped_metrics(d, by).rename(columns={by: "group"})
            per_model_group.append(g.assign(model=name, group_type=by))
    pd.concat(per_model_group).to_csv(ML_REPORTS / "test_metrics_by_group_all_models.csv",
                                      index=False)

    pd.concat(all_results, ignore_index=True).to_csv(ML_REPORTS / "validation_experiments.csv",
                                                     index=False)
    cmp_df.to_csv(ML_REPORTS / "model_comparison.csv", index=False)
    bt.to_csv(ML_REPORTS / "backtest_by_year.csv", index=False)
    val_pred.to_parquet(ML_REPORTS / "predictions_validation_2025.parquet", index=False)
    test_pred.to_parquet(ML_REPORTS / "predictions_test_2026.parquet", index=False)

    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8")) \
        if config.MANIFEST_PATH.exists() else {}
    run_config = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "quick_mode": quick,
        "splits": {"train": f"{F.TRAIN_YEARS[0]}-{F.TRAIN_YEARS[1]}",
                   "validation": str(F.VALIDATION_YEAR),
                   "test": f"{F.TEST_YEAR} (Jan-Nov; December partial month excluded)",
                   "final_models_trained_on": "2017-2025"},
        "rows": {"train": len(train), "validation": len(valid), "test": len(test)},
        "target": "log(resale_price); predictions converted back to SGD",
        "selection_metric": "validation MAE (RMSE as tie-break)",
        "best_model": best_name,
        "chosen_setups": {k: asdict(v) for k, v in chosen.items()},
        "random_state": 42,
        "data_sources": {k: {"sha256": v.get("sha256"), "downloaded_at": v.get("downloaded_at")}
                         for k, v in manifest.items()},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "runtime_minutes": round((time.perf_counter() - started) / 60, 1),
    }
    (ML_REPORTS / "training_config.json").write_text(json.dumps(run_config, indent=2),
                                                     encoding="utf-8")
    metrics = {"comparison": cmp_df.to_dict("records"), "best_model": best_name}
    (ML_REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str),
                                             encoding="utf-8")
    log.info("Finished in %.1f minutes", run_config["runtime_minutes"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
