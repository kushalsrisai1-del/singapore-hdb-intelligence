"""Explainable AI: exact SHAP values (custom implementation) and permutation importance.

Why a custom implementation?
    The `shap` library could not be loaded on the development machine (Windows Smart App
    Control blocked one of its SciPy dependencies). The model has only a few inputs (8), so exact
    SHAP values can be computed directly by checking all 2^M combinations (256 for 8 inputs).

What is a SHAP value? (interventional / "marginal" Shapley values)
    For one flat x and a reference ("background") sample of flats B:
      v(S) = average model output when the inputs in S take x's values and the other
             inputs take each background flat's values.
      SHAP value of input i = weighted average, over all combinations S not containing i,
             of the change v(S + i) - v(S). Weight = |S|! (M - |S| - 1)! / M!.
    Property used to check correctness ("efficiency"):
      baseline v(empty) + sum of all SHAP values = model output for x, exactly.

Log-price model:
    The model predicts log(price). SHAP values are computed on that log output, where they
    add up exactly. exp(SHAP value) is a multiplicative factor (e.g. 1.10 = +10%). The dollar
    breakdown is derived from the exact log-scale values (see `dollar_steps`).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hdb import evaluate as E

FEATURE_LABELS = {
    "town": "Town",
    "flat_type": "Flat type",
    "flat_model": "Flat model",
    "floor_area_sqm": "Floor area",
    "storey_mid": "Storey",
    "remaining_lease_years": "Remaining lease",
    "lease_commence_year": "Lease start year",
    "time_index": "Sale date",
    "rpi_lag1": "Price index (previous quarter)",
}


# ---------------------------------------------------------------- exact Shapley engine

def coalition_masks(n_features: int) -> np.ndarray:
    """All 2^M on/off combinations of inputs, as a boolean matrix (2^M x M)."""
    return np.array(list(itertools.product([False, True], repeat=n_features)), dtype=bool)


def shapley_weight_matrix(masks: np.ndarray) -> np.ndarray:
    """Matrix W (M x 2^M) such that SHAP values = W @ v, where v holds v(S) for each mask.

    For input i and every combination S without i:
        W[i, S + i] += w(|S|),  W[i, S] -= w(|S|),  w(s) = s! (M - s - 1)! / M!
    """
    n_masks, m = masks.shape
    index = {tuple(row): k for k, row in enumerate(masks)}
    weights = [math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)
               for s in range(m)]
    w_mat = np.zeros((m, n_masks))
    for k, row in enumerate(masks):
        size = int(row.sum())
        for i in range(m):
            if not row[i]:
                with_i = row.copy()
                with_i[i] = True
                w_mat[i, index[tuple(with_i)]] += weights[size]
                w_mat[i, k] -= weights[size]
    return w_mat


class ExactShapley:
    """Exact interventional SHAP values for any function of a numeric matrix.

    predict_fn: maps an (n x M) array to n outputs.
    background: (B x M) reference rows. The baseline is the average output over them.
    """

    def __init__(self, predict_fn: Callable[[np.ndarray], np.ndarray], background: np.ndarray,
                 max_rows_per_call: int = 250_000):
        self.predict_fn = predict_fn
        self.background = np.asarray(background, dtype=float)
        if self.background.ndim != 2 or len(self.background) == 0:
            raise ValueError("background must be a non-empty 2-D array")
        self.n_features = self.background.shape[1]
        if self.n_features > 12:
            raise ValueError("Exact enumeration is only practical for <= 12 inputs")
        self.masks = coalition_masks(self.n_features)
        self.weights = shapley_weight_matrix(self.masks)
        self.max_rows_per_call = max_rows_per_call
        self.base_value = float(np.mean(self.predict_fn(self.background)))

    def _coalition_values(self, x: np.ndarray) -> np.ndarray:
        """v(S) for every combination S, for one row x. Shape (2^M,)."""
        bg = self.background
        hybrid = np.where(self.masks[:, None, :], x[None, None, :], bg[None, :, :])
        # Many mixed rows are the same (x and a background flat share a value): ask once
        flat, back = np.unique(hybrid.reshape(-1, self.n_features), axis=0, return_inverse=True)
        out = np.empty(len(flat))
        step = self.max_rows_per_call
        for start in range(0, len(flat), step):
            out[start:start + step] = self.predict_fn(flat[start:start + step])
        return out[back.ravel()].reshape(len(self.masks), len(bg)).mean(axis=1)

    def shap_values(self, X: np.ndarray) -> np.ndarray:
        """SHAP values for each row of X. Shape (n x M)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} inputs, got {X.shape[1]}")
        return np.vstack([self.weights @ self._coalition_values(x) for x in X])


# ---------------------------------------------------------------- wrapper for our model

@dataclass
class Explanation:
    """SHAP explanation of one or more predictions (log-price scale)."""
    features: list[str]
    base_value: float           # average log-price prediction over the background
    values: np.ndarray          # SHAP values, n x M (log scale)
    raw_prediction: np.ndarray  # model log-price output per row

    @property
    def base_price(self) -> float:
        return float(np.exp(self.base_value))

    @property
    def predicted_price(self) -> np.ndarray:
        return np.exp(self.raw_prediction)

    def additivity_error(self) -> float:
        """Largest |baseline + sum(SHAP) - model output| (should be ~0)."""
        return float(np.max(np.abs(self.base_value + self.values.sum(axis=1)
                                   - self.raw_prediction)))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.values, columns=self.features)


class ModelExplainer:
    """Exact SHAP for the saved price model (LogTargetRegressor around a sklearn Pipeline).

    Inputs are encoded once with the model's own fitted preprocessing, then the tree
    ensemble is called directly. Its output is the model's log-price prediction.
    """

    def __init__(self, model, background: pd.DataFrame):
        if getattr(model, "index_col", None) is not None:
            raise ValueError("Index-adjusted models are not supported by this explainer")
        pipe = model.regressor_
        self.model = model
        self.prep = pipe.named_steps["prep"]
        self.estimator = pipe.named_steps["model"]
        # Column order of the encoded matrix = order of the fitted transformers.
        self.features = [c for name, _t, cols in self.prep.transformers_
                         if name != "remainder" for c in cols]
        self.background_df = background[self.features].copy()
        self.engine = ExactShapley(self.estimator.predict, self.encode(self.background_df))

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.prep.transform(df), dtype=float)

    def raw_predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(self.encode(df))

    def explain(self, df: pd.DataFrame) -> Explanation:
        enc = self.encode(df)
        return Explanation(self.features, self.engine.base_value, self.engine.shap_values(enc),
                           self.estimator.predict(enc))


def sample_background(df: pd.DataFrame, size: int = 100, seed: int = 0) -> pd.DataFrame:
    """Reference flats: a fixed random sample of the model's training data."""
    return df.sample(min(size, len(df)), random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------- turning values into words

def dollar_steps(explanation: Explanation, row: int = 0) -> pd.DataFrame:
    """Break one prediction into dollar steps that add up exactly.

    Start from the baseline price and apply each input's factor exp(SHAP) in order of size
    (largest effect first). Each step = price after the factor - price before it.
    The percentage effect exp(SHAP) - 1 does not depend on the order; the dollar amounts
    depend slightly on it, because effects multiply rather than add.
    """
    phi = explanation.values[row]
    order = np.argsort(-np.abs(phi))
    price = explanation.base_price
    rows = []
    for i in order:
        new_price = price * math.exp(phi[i])
        rows.append({"feature": explanation.features[i],
                     "label": FEATURE_LABELS.get(explanation.features[i],
                                                 explanation.features[i]),
                     "shap_log": float(phi[i]), "pct_effect": (math.exp(phi[i]) - 1) * 100,
                     "dollar_effect": new_price - price})
        price = new_price
    return pd.DataFrame(rows)


def global_importance(explanation: Explanation) -> pd.DataFrame:
    """Mean absolute SHAP value per input (average size of its effect, log scale)."""
    vals = np.abs(explanation.values).mean(axis=0)
    out = pd.DataFrame({"feature": explanation.features, "mean_abs_shap": vals})
    out["label"] = out["feature"].map(FEATURE_LABELS)
    out["approx_pct_effect"] = (np.exp(out["mean_abs_shap"]) - 1) * 100
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- permutation importance

def permutation_importance_mae(model, data: pd.DataFrame, groups: dict[str, list[str]],
                               n_repeats: int = 5, seed: int = 0,
                               target: str = "resale_price") -> pd.DataFrame:
    """Increase in MAE (SGD) when an input (or group of inputs) is randomly shuffled.

    Shuffling breaks the link between that input and the price while keeping its values
    realistic. A big increase means the model relies on it. Correlated inputs share
    information, so they are also shuffled together as a group.
    """
    rng = np.random.default_rng(seed)
    y = data[target].to_numpy()
    base_mae = E.regression_metrics(y, model.predict(data))["mae"]
    rows = []
    for name, cols in groups.items():
        increases = []
        for _ in range(n_repeats):
            shuffled = data.copy()
            perm = rng.permutation(len(data))
            for c in cols:
                shuffled[c] = data[c].to_numpy()[perm]
            increases.append(E.regression_metrics(y, model.predict(shuffled))["mae"] - base_mae)
        rows.append({"input": name, "columns": "+".join(cols), "baseline_mae": base_mae,
                     "mae_increase": float(np.mean(increases)),
                     "mae_increase_std": float(np.std(increases)),
                     "pct_increase": float(np.mean(increases) / base_mae * 100)
                     if base_mae > 0 else float("nan")})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False).reset_index(drop=True)
