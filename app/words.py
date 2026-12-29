"""Plain names used on every page, so the same thing is always called the same.

Only what visitors read changes here. Column names, saved results and the model keep their names.
"""

from __future__ import annotations

# The eight details the estimator uses (plus years left, used by the earlier version)
DETAILS = {
    "town": "Town",
    "flat_type": "Flat type",
    "flat_model": "Flat design",
    "floor_area_sqm": "Size",
    "storey_mid": "Floor level",
    "remaining_lease_years": "Years left on the lease",
    "lease_commence_year": "Year the lease began",
    "time_index": "Sale date",
    "rpi_lag1": "HDB price index",
}
MEDIAN = "half sold for more, half for less"
PSM = "Price per square metre (psm) is the price divided by the flat's size."
DESIGN_HELP = "HDB's name for the layout and age group of a flat. HDB calls this the 'flat model'."
LEASE = "HDB flats come with a 99-year lease, so older flats have fewer years left."

# Short forms: always the full name with a plain meaning
MAE = "Mean Absolute Error (MAE)"
MAE_MEANING = "the average miss in dollars"
RMSE = "Root Mean Squared Error (RMSE)"
RMSE_MEANING = "the average miss in dollars, with big misses counting more"
R2 = "R-squared (R²)"
R2_MEANING = "how closely estimates follow real prices; 1 is perfect"
SHAP = "SHapley Additive exPlanations (SHAP)"
SHAP_MEANING = "a way to share out an estimate fairly between the flat's details"


def label_steps(steps):
    """The estimate's steps with the plain name of each detail."""
    return steps.assign(label=steps["feature"].map(DETAILS))
