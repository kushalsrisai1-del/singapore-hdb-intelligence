"""Turn user-facing flat details into model inputs, and predict with the selected model.

The prediction form asks for things an owner or buyer knows:
    town, flat type, flat model, floor area, storey range, lease start year, sale month.
It does NOT ask for remaining lease (removed from the model) or the price index (looked up
automatically: the latest quarter published BEFORE the sale quarter, never the current one).

See docs/prediction_form_requirements.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hdb import features as F

FLOOR_AREA_RANGE = (20.0, 400.0)
STOREY_RANGE = (1, 60)
EARLIEST_LEASE_YEAR = 1960


@dataclass
class FlatDetails:
    town: str
    flat_type: str
    flat_model: str
    floor_area_sqm: float
    storey_lower: int
    storey_upper: int
    lease_commence_year: int
    sale_month: pd.Timestamp


@dataclass
class ModelInput:
    frame: pd.DataFrame                      # one row, columns in model input order
    notes: list[str] = field(default_factory=list)  # caveats to show the user


def latest_published_index(rpi: pd.DataFrame, sale_month: pd.Timestamp) -> tuple[float, str, int]:
    """Index of the latest quarter BEFORE the sale quarter that exists in the data.

    Returns (value, 'YYYYQn', how many quarters back it is). 1 = previous quarter (normal).
    """
    target = pd.Period(sale_month, freq="Q") - 1
    periods = pd.PeriodIndex.from_fields(year=rpi["year"], quarter=rpi["quarter"], freq="Q")
    series = pd.Series(rpi["rpi"].to_numpy(), index=periods).sort_index()
    available = series[series.index <= target]
    if available.empty:
        raise ValueError("No published price index before this sale date")
    quarter = available.index[-1]
    lag = (pd.Period(sale_month, freq="Q") - quarter).n
    return float(available.iloc[-1]), str(quarter), int(lag)


def validate(details: FlatDetails, categories: dict[str, list[str]]) -> None:
    for name in ("town", "flat_type", "flat_model"):
        value = getattr(details, name)
        if value not in categories[name]:
            raise ValueError(f"Unknown {name.replace('_', ' ')}: {value}")
    lo, hi = FLOOR_AREA_RANGE
    if not lo <= details.floor_area_sqm <= hi:
        raise ValueError(f"Size must be between {lo:.0f} and {hi:.0f} square metres")
    s_lo, s_hi = STOREY_RANGE
    if not (s_lo <= details.storey_lower <= details.storey_upper <= s_hi):
        raise ValueError("Floor level is not valid")
    if not EARLIEST_LEASE_YEAR <= details.lease_commence_year <= details.sale_month.year:
        raise ValueError("The year the lease began must be between 1960 and the sale year")
    if details.sale_month < pd.Timestamp(F.MODEL_START_YEAR, 1, 1):
        raise ValueError("Sale date must be January 2017 or later")


def build_model_input(details: FlatDetails, rpi: pd.DataFrame, metadata: dict) -> ModelInput:
    """Create the model's input row in the exact order recorded in the model metadata."""
    validate(details, metadata["categories"])
    month = pd.Timestamp(details.sale_month).to_period("M").to_timestamp()
    index_value, quarter, lag = latest_published_index(rpi, month)
    values = {
        "town": details.town,
        "flat_type": details.flat_type,
        "flat_model": details.flat_model,
        "floor_area_sqm": float(details.floor_area_sqm),
        "storey_mid": (details.storey_lower + details.storey_upper) / 2,
        "lease_commence_year": float(details.lease_commence_year),
        "time_index": int((month.year - F.MODEL_START_YEAR) * 12 + month.month - 1),
        "rpi_lag1": index_value,
    }
    order = metadata["input_features"]
    if set(order) != set(values):
        raise RuntimeError(f"Form inputs {sorted(values)} do not match model inputs "
                           f"{sorted(order)}")
    q = pd.Period(quarter, freq="Q")
    months = f"{q.start_time:%B} to {q.end_time:%B %Y}"
    notes = [f"HDB price index used: {months}, the latest from before "
             "the three-month period of the sale."]
    if lag > 1:
        notes.append("The price index for the three months before the sale is not in our data "
                     f"yet, so we use {months}. The estimate may miss recent price "
                     "changes.")
    max_lease = metadata["lease_commence_year_range_in_training"][1]
    if details.lease_commence_year > max_lease:
        notes.append(f"This lease began in {details.lease_commence_year}, later than any past sale "
                     f"our estimator learned from (latest {max_lease}). The estimate is less "
                     "reliable and may be too low.")
    remaining = 99 - (month.year + (month.month - 1) / 12
                      - (details.lease_commence_year + 0.5))
    notes.append(f"About {remaining:.0f} years left on the lease (for information only; not used "
                 "in the estimate).")
    return ModelInput(pd.DataFrame([values])[order], notes)


def predict_price(model, details: FlatDetails, rpi: pd.DataFrame, metadata: dict
                  ) -> tuple[float, ModelInput]:
    inp = build_model_input(details, rpi, metadata)
    return float(np.asarray(model.predict(inp.frame))[0]), inp
