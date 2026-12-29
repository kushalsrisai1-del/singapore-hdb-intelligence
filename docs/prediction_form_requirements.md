# Prediction Form Requirements (implemented in Milestone 6: see prediction_interface.md)

The form collects details an owner or buyer knows. `src/hdb/predict.py` turns them into the
selected model's 8 inputs (`build_model_input`, `predict_price`). The tests in
`tests/test_selection.py` confirm the form reproduces the saved 2026 test predictions exactly.

The page uses plainer labels: **Flat design** (flat model), **Square metres** (floor area),
**Floor level** (storey range) and **Year the lease began** (lease start year).

## Fields

| Field shown to user | Type | Allowed values | Becomes model input |
|---|---|---|---|
| Town | Dropdown | 26 towns the model learned (`metadata.categories.town`) | `town` |
| Flat type | Dropdown | 7 flat types | `flat_type` |
| Flat model | Dropdown | 21 flat models (ideally filtered to combinations seen with the chosen flat type) | `flat_model` |
| Floor area (sqm) | Number | 20–400; suggest the typical range for the flat type (e.g. 4-room 84–106) | `floor_area_sqm` |
| Storey range | Dropdown (e.g. "07 TO 09") | 1–60 | `storey_mid` = middle of the range |
| Lease start year | Number | 1960 to the sale year | `lease_commence_year` |
| Sale month | Month picker | January 2017 or later; default the current month | `time_index` = months since Jan 2017 |

**Not asked:**
- **Remaining lease:** no longer a model input. Shown for information only, calculated as
  99 − (sale date − lease start year, assuming a mid-year lease start).
- **Price index:** looked up automatically. The form uses the latest quarter **before** the sale
  quarter that is in the data, and never the current quarter, which is not yet published. If the
  previous quarter is missing (e.g. early in a quarter), it uses the latest available quarter and
  tells the user the estimate may lag recent market changes. The final app should refresh the
  index data so it uses the latest **published** figure.

## Messages to show with every estimate
- The estimate is based on past sales and is **not an HDB valuation**.
- The price index quarter that was used.
- If the lease start year is after 2021 (newer than any training flat): the estimate is less
  reliable and may be too low.
- The typical error range: half of 2026 test estimates were within 3.6% of the actual price,
  and 89% within ±10%.

## Validation rules (implemented)
- Unknown town, flat type or flat model: rejected.
- Floor area outside 20–400 sqm: rejected.
- Storey lower floor above upper floor, or outside 1–60: rejected.
- Lease start year before 1960 or after the sale year: rejected.
- Sale month before January 2017: rejected (outside the model's data).

## Input order
The model metadata records `input_features` (the order the form builds) and
`encoded_feature_order` (the order inside the saved pipeline). The pipeline selects columns by
name, so both orders give identical predictions (tested). `load_selected()` refuses to load a
model whose inputs do not match its metadata.
