"""Evaluation metrics and error analysis. All metrics are in SGD unless stated.

- MAE: average size of the error in dollars. Easy to explain.
- RMSE: like MAE but punishes big errors more (errors are squared before averaging).
- R²: share of the variation in prices the model explains (1.0 = perfect, 0 = no better
  than always predicting the average).
- MAPE / median APE: error as a percentage of the actual price.
- Within 10%: share of predictions within ±10% of the actual price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        raise ValueError("No rows to evaluate")
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "rows": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "mape_pct": float(np.mean(ape) * 100),
        "median_ape_pct": float(np.median(ape) * 100),
        "within_10pct": float(np.mean(ape <= 0.10) * 100),
        "mean_error": float(np.mean(err)),  # > 0 means over-prediction on average
    }


def add_errors(df: pd.DataFrame, pred_col: str = "predicted_price",
               actual_col: str = "resale_price") -> pd.DataFrame:
    out = df.copy()
    out["error"] = out[pred_col] - out[actual_col]
    out["abs_error"] = out["error"].abs()
    out["pct_error"] = out["error"] / out[actual_col] * 100
    out["abs_pct_error"] = out["pct_error"].abs()
    return out


def grouped_metrics(df: pd.DataFrame, by: str | list[str],
                    pred_col: str = "predicted_price") -> pd.DataFrame:
    """Metrics per group (e.g. town, flat type, month)."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        m = regression_metrics(g["resale_price"], g[pred_col])
        rows.append({**({by: key} if isinstance(by, str) else dict(zip(by, key, strict=True))),
                     **m})
    return pd.DataFrame(rows)


def large_errors(df: pd.DataFrame, threshold_pct: float = 20.0) -> pd.DataFrame:
    """Rows where the prediction is off by more than `threshold_pct` percent."""
    d = add_errors(df) if "abs_pct_error" not in df else df
    return d[d["abs_pct_error"] > threshold_pct].sort_values("abs_pct_error", ascending=False)


def share_by(df_subset: pd.DataFrame, df_all: pd.DataFrame, col: str, top: int = 10
             ) -> pd.DataFrame:
    """Compare category shares among large errors vs all rows (over-represented groups)."""
    a = df_subset[col].value_counts(normalize=True)
    b = df_all[col].value_counts(normalize=True)
    out = pd.DataFrame({"share_of_large_errors_pct": a * 100, "share_of_all_rows_pct": b * 100})
    out = out.fillna(0)
    out["ratio"] = out["share_of_large_errors_pct"] / out["share_of_all_rows_pct"]
    return out.sort_values("share_of_large_errors_pct", ascending=False).head(top)
