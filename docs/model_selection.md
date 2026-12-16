# Model Selection Record

## Current selected model

**Gradient Boosting, 8 inputs** (remaining lease removed). Selected on 16 Dec 2026, with
approval, after the controlled experiment in
[experiment_remaining_lease.md](experiment_remaining_lease.md).

| Item | Value |
|---|---|
| Model file | `models/selected/gradient_boosting_8_inputs.joblib` (tracked in Git; used by the app) |
| Metadata | `reports/selected_model/metadata.json` (inputs, input order, categories, settings, versions, data checksums) |
| Inputs | town, flat type, floor area, storey, flat model, lease start year, sale date, previous-quarter price index |
| Order inside the model | town, flat type, flat model, floor area, storey, lease start year, sale date, price index (categories first). Columns are matched by name, so the order of a DataFrame passed in does not matter (tested) |
| Settings | Same as Milestone 4: learning rate 0.05, 1,500 trees, 63 leaves, seed 42; target log(price) |
| Trained on | 2017-01 to 2025-12 (222,066 sales) |
| Reproduce | `python -m hdb.selection` (refuses to run again once the 2026 test exists) |

## Previous model (kept for comparison)
Milestone 4 Gradient Boosting with 9 inputs: `models/gradient_boosting.joblib` and all
results in `reports/ml/` are unchanged. Its explanations are archived in
`reports/archive/xai_m4_9_inputs/`.

## How the decision was made
1. **Milestone 5 overlap study:** remaining lease is almost a copy of lease start year plus
   sale date (R² 0.9996).
2. **Controlled experiment** (validation only, 2026 untouched): better in all 7 years from
   2019 to 2025. On 2025, MAE was −2.7% (95% CI −$884 to −$673 per sale).
3. **Approval** to adopt it, retrain on 2017–2025 and run the 2026 test once.
4. **The 2026 test was run once** (`reports/selected_model/test_2026_metrics.json`). The script
   refuses to run it again.

## 2026 test (Jan–Nov, 23,900 sales)

| Model | MAE | RMSE | R² | Median error | Within ±10% | Average bias |
|---|---|---|---|---|---|---|
| Milestone 4 (9 inputs, historical result) | $31,678 | $46,447 | 0.9558 | 3.60% | 89.40% | +$2,422 |
| **Selected (8 inputs)** | **$31,221** | **$45,789** | **0.9570** | **3.55%** | **89.47%** | +$2,483 |
| Change | **−1.4%** | **−1.4%** | +0.001 | −0.05 pts | +0.07 pts | ≈ same |

- **Paired comparison** on the same 23,900 sales: MAE change −$456, with a 95% CI of
  **−$560 to −$356**. The interval excludes 0. 52% of sales improved and 48% got worse.
- **Smaller than on validation** (−2.7%). This is normal: a test year is further from the
  training data, and some of the validation gain may be specific to those years. The direction
  is confirmed.
- **The Milestone 4 numbers** were taken from its saved predictions, not recomputed. They match
  the reported $31,677.59.

### By group (2026 test)

- **Months:** better in all 11 (−0.6% to −2.5%).
- **Flat types:**
  - 4-room −2.1%, 5-room −1.4%, 3-room −1.2%, executive −0.1%.
  - 2-room +2.1% worse (692 sales).
  - 1-room and multi-generation: too few sales to judge.
- **Remaining-lease bands:** better in 5 of 6. 50–60 years is +0.6% worse (5,413 sales).
- **Towns:** better in 19 of 26, from Bukit Merah −5.0% to Jurong East +4.0%.
- **Main flat models:** Model A −2.3%, Premium Apartment −2.7%, Improved −1.1%. New Generation
  and Simplified are within ±0.4%.
- **Errors over 20%:** 209 sales vs 206 before (practically the same).
- **Flats with a lease start after 2021** (299 sales): still poorly estimated. MAE $88,584 vs
  $90,278, and both models estimate too low by about $75,000 on average. Removing remaining
  lease does **not** fix the very-new-flat limitation.

## Why adopt it
- **Consistent:** better on 2019–2025 validation years and on the untouched 2026 test.
- **Simpler:** 8 inputs instead of 9, and no near-duplicate input.
- **Easier to use:** owners know their lease start year; remaining lease changes every month.
  The prediction form now asks for lease start year (see
  [prediction_form_requirements.md](prediction_form_requirements.md)).

## Limitations (unchanged)
- Very new flats (lease start after 2021) are under-estimated.
- Rare flat types have few examples.
- Accuracy falls when the market moves quickly (drift).
- Location is town-level only.
- Estimates are not valuations.
- The improvement is modest: about $450–800 less error per sale on average. Individual sales
  can still be over- or under-estimated by more than 20%.
