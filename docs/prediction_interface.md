# Prediction Interface (Milestone 6)

The app's **Estimate a price** page, where a user enters a flat's details and gets an estimated
resale price, a likely range and a plain-English explanation.

```powershell
streamlit run app/estimator_app.py --server.port 8504   # http://localhost:8504
```

It uses **only the selected 8-input model** (`reports/selected_model/metadata.json`). The model
is loaded through `hdb.selection.load_selected()`, which refuses a model whose inputs do not
match its metadata. Nothing is retrained.

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Form | Town, flat type, flat model (only models sold as that flat type in 2017–2025), floor area, storey range, sale year and month (Jan 2017 to the current month), lease start year | `app/estimator_app.py` |
| 2. Remaining lease | Calculated for display only: 99 − (sale date − lease start, mid-year assumption) | `estimator.remaining_lease_years` |
| 3. Price index | Latest published quarter before the sale quarter, looked up automatically | `predict.latest_published_index` |
| 4. Validation | Unknown categories, floor area outside 20–400 sqm, invalid storey range, lease start after the sale year, sale before 2017 | `predict.validate` |
| 5. Estimate | `model.predict` on the 8 inputs, in the order recorded in the metadata | `estimator.estimate` |
| 6. Likely range | Covers 80% of the selected setup's errors on **2025 validation** sales (−7.7% to +4.9%). The 2026 test data is not used, so it stays untouched | `estimator.error_quantiles` |
| 7. Explanation | Exact SHAP values (custom implementation, Milestone 5), shown as a step-by-step chart, with the biggest steps in words. Checked against the prediction every time | `estimator.estimate`, `explain.ModelExplainer` |
| 8. Warnings | Lease start after 2021 (beyond training data); rare or unseen flat type + model combination (under 50 sales); floor area outside the typical 5th–95th percentile range for the flat type | `estimator.input_warnings` |
| 9. Context | Real recent sales in the same town and flat type (±10 sqm, last 12 months), closest first by size, model, lease, floor and date. The closest 15 are listed with their distance from the estimate. Shown for context only; not used by the model | `estimator.comparable_sales` |

The page opens with an estimate for an example flat. After changing the form, the user presses
**Estimate a price**; until then, the page reminds them to press it. The bar that
appears further down the page changes the town, flat type or floor level at once.

## Tests

`tests/test_estimator.py` (16 tests) and `tests/test_estimator_app.py` (8 full-workflow tests
using Streamlit's `AppTest`):
- **Input validation:** invalid lease year, unknown town, storey parsing.
- **Warnings:** new flat, rare and unseen combinations, unusual floor area.
- **Range and remaining-lease calculations:** checked against known values.
- **Accuracy:** for 30 random 2026 sales, the interface reproduces the saved predictions of the
  selected model exactly. The explanation steps add up to the estimate.
- **Full user workflow:**
  - start page;
  - default estimate equals the model's output;
  - changed details trigger a re-estimate prompt;
  - new-flat warning;
  - flat model list filtered by flat type;
  - unusual floor area;
  - earliest allowed sale month (Jan 2017).

## Browser verification (16 Dec 2026)
- **Default flat** (Tampines, 4-room, Model A, 93 sqm, floors 7–9, lease 2000, Dec 2026): the
  page showed **$657,631**. `model.predict` gives $657,631.38 for the same inputs. Likely range
  $627,201–$712,240; price index 2026Q3.
- **New flat** (Bedok, same details, lease 2022): the page showed **$898,807** (model:
  $898,806.68) with the beyond-training-data warning.
- Changing a detail showed the "press Estimate price" prompt (the button now says "Estimate a price").
- **Phone width (375 px):** the form and results stack vertically with no sideways scrolling.
- No errors in the page or server logs.

## Limitations
- Estimates are statistical summaries of past sales, **not HDB valuations**.
- Flats with a lease start after 2021 are likely to be under-estimated (typically about 16%
  for new Bedok flats sold in 2026; more than a third were over 20% too low).
- Rare flat types and models have few examples.
- **Market changes:** the model reacts to turns with a delay. Sale months after the latest data
  (November 2026) are treated like the most recent market.
- **Not used by the model:** exact location within the town, condition, renovation, view,
  facing and amenities.
- **The likely range is an average:** it reflects typical errors across all flats and is not
  tailored to each one. Individual flats can be off by more than 20%.
- **Explanation speed:** each explanation takes about 0.4 seconds (longer when the computer is
  busy). Repeat views are cached.
