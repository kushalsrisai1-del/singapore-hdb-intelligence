"""Model definitions: baseline, linear regression, random forest, gradient boosting.

All models:
- learn from the log of the price (errors behave like percentages; prices are skewed),
- return predictions in SGD,
- learn every encoding/statistic from the training data only (inside the pipeline).

`IndexAdjustedRegressor` optionally removes the market level before training: it divides
each price by the lagged Resale Price Index, so the model learns "price relative to the
market" and is then scaled back with the index known at prediction time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from hdb.features import CATEGORICAL

RANDOM_STATE = 42


class GroupMedianBaseline(BaseEstimator, RegressorMixin):
    """Predict the median price of the same town and flat type in recent training data.

    Uses only the last `recent_months` of the training data, because prices drift over
    time. Falls back to the flat type median, then the overall median, for unseen groups.
    """

    def __init__(self, group_cols=("town", "flat_type"), fallback_col="flat_type",
                 recent_months: int = 12, time_col: str = "time_index"):
        self.group_cols = group_cols
        self.fallback_col = fallback_col
        self.recent_months = recent_months
        self.time_col = time_col

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        recent = X[self.time_col] > X[self.time_col].max() - self.recent_months
        Xr, yr = X[recent], y[recent]
        self.group_medians_ = yr.groupby([Xr[c] for c in self.group_cols]).median()
        self.fallback_medians_ = yr.groupby(Xr[self.fallback_col]).median()
        self.global_median_ = float(yr.median())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_frame(X[list(self.group_cols)])
        pred = pd.Series(self.group_medians_.reindex(keys).values, index=X.index)
        pred = pred.fillna(X[self.fallback_col].map(self.fallback_medians_))
        return pred.fillna(self.global_median_).to_numpy(dtype=float)


class LogTargetRegressor(BaseEstimator, RegressorMixin):
    """Fit on log(price), optionally relative to the lagged price index; predict in SGD."""

    def __init__(self, regressor, index_col: str | None = None):
        self.regressor = regressor
        self.index_col = index_col

    def _offset(self, X: pd.DataFrame) -> np.ndarray:
        if self.index_col is None:
            return np.zeros(len(X))
        return np.log(X[self.index_col].to_numpy(dtype=float))

    def fit(self, X: pd.DataFrame, y):
        z = np.log(np.asarray(y, dtype=float)) - self._offset(X)
        self.regressor_ = clone(self.regressor).fit(X, z)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.regressor_.predict(X) + self._offset(X))


def _split_features(features: list[str]) -> tuple[list[str], list[str]]:
    cats = [f for f in features if f in CATEGORICAL]
    nums = [f for f in features if f not in CATEGORICAL]
    return cats, nums


def make_linear(features: list[str]) -> Pipeline:
    cats, nums = _split_features(features)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
        ("num", StandardScaler(), nums),
    ])
    return Pipeline([("prep", pre), ("model", LinearRegression())])


def _ordinal_prep(features: list[str]) -> tuple[ColumnTransformer, list[bool]]:
    cats, nums = _split_features(features)
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), cats),
        ("num", "passthrough", nums),
    ])
    return pre, [True] * len(cats) + [False] * len(nums)


def make_random_forest(features: list[str], **params: Any) -> Pipeline:
    pre, _ = _ordinal_prep(features)
    defaults = dict(n_estimators=150, min_samples_leaf=5, max_features=0.6, max_depth=22,
                    n_jobs=-1, random_state=RANDOM_STATE)
    return Pipeline([("prep", pre),
                     ("model", RandomForestRegressor(**{**defaults, **params}))])


def make_gradient_boosting(features: list[str], **params: Any) -> Pipeline:
    pre, cat_mask = _ordinal_prep(features)
    defaults = dict(learning_rate=0.08, max_iter=800, max_leaf_nodes=63, min_samples_leaf=20,
                    l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE)
    model = HistGradientBoostingRegressor(categorical_features=cat_mask,
                                          **{**defaults, **params})
    return Pipeline([("prep", pre), ("model", model)])


MODEL_FACTORIES = {
    "linear_regression": make_linear,
    "random_forest": make_random_forest,
    "gradient_boosting": make_gradient_boosting,
}

MODEL_LABELS = {
    "baseline": "Baseline (town × flat type median)",
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def build_model(name: str, features: list[str], index_col: str | None = None,
                **params: Any) -> BaseEstimator:
    """Create an unfitted model. `index_col` enables the index-adjusted target."""
    if name == "baseline":
        return GroupMedianBaseline()
    if name not in MODEL_FACTORIES:
        raise ValueError(f"Unknown model: {name}")
    pipe = MODEL_FACTORIES[name](features, **params)
    return LogTargetRegressor(pipe, index_col=index_col)
