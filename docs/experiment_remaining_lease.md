# Experiment: removing `remaining_lease` (after Milestone 5)

**Status: adopted** (approved 16 Dec 2026). The 8-input model is now the selected model. Its
one-time 2026 test gave MAE $31,221 vs $31,678 (−1.4%). See
[model_selection.md](model_selection.md). The Milestone 4 model and its results are kept
unchanged for comparison.

```powershell
python -m hdb.experiment_remaining_lease   # about 2 minutes
```

Outputs: `reports/experiments/no_remaining_lease/`. Experimental model (trained 2017–2024):
`models/experimental/` (not tracked by Git).

## Why test this?
The Milestone 5 overlap study found that remaining lease can be calculated from lease start
year and sale date almost perfectly (R² = 0.9996). Removing it improved validation error in
2023–2025.

## Method (identical to Milestone 4 except one input)

| Item | Setting |
|---|---|
| Model | Gradient Boosting, same settings (learning rate 0.05, 1,500 trees, 63 leaves), same seed |
| Inputs | Original 9 minus `remaining_lease_years`: town, flat type, floor area, storey, flat model, lease start year, sale date, previous-quarter price index |
| Training | 2017–2024 |
| Validation | 2025, plus each year 2019–2024 (trained only on earlier years) |
| 2026 test | **Not used.** The script drops all 2026 rows and checks that none slip in |

**Leakage and side-effect checks:**
- The original model was rebuilt in the same run and reproduces the Milestone 4 validation
  MAE exactly ($28,759.62). The comparison is therefore like for like.
- Exactly one input differs; a test checks this.
- No new inputs and no price-derived inputs. Settings and seed are unchanged.
- No 2026 rows are used at any point; a test checks the guard.
- Hyperparameters were **not** re-tuned for the smaller input set. If anything, this
  disadvantages the experimental model.

## Results

### 2025 validation

| Model | MAE | RMSE | R² | Median error | Within ±10% | Average bias |
|---|---|---|---|---|---|---|
| Original (9 inputs) | $28,760 | $40,725 | 0.9602 | 3.45% | 92.9% | −$11,747 |
| Without remaining lease | **$27,976** | **$39,620** | **0.9623** | **3.36%** | **93.3%** | −$11,627 |
| Change | **−2.7%** | **−2.7%** | +0.002 | −0.09 pts | +0.4 pts | ≈ same |

**Is it more than chance?** A paired bootstrap (2,000 resamples of the same 25,084 sales)
gives an MAE change of −$784, with a 95% confidence interval of **−$884 to −$673**. The interval
does not include 0, so the improvement is very unlikely to be a fluke of this sample. Individual
sales: 53% improved and 47% got worse. Most predictions barely move (median change 0.7%,
95% of sales within 2.6%, largest change 8.0%).

### Individual years (each trained only on earlier years)

| Year | Original MAE | Experimental MAE | MAE change | RMSE change |
|---|---|---|---|---|
| 2019 | $25,954 | $24,974 | −3.8% | −4.1% |
| 2020 | $25,560 | $24,571 | −3.9% | −2.8% |
| 2021 | $37,677 | $36,764 | −2.4% | −2.4% |
| 2022 | $35,599 | $34,823 | −2.2% | −2.7% |
| 2023 | $28,027 | $26,932 | −3.9% | −3.9% |
| 2024 | $36,225 | $36,138 | −0.2% | −0.7% |
| 2025 | $28,760 | $27,976 | −2.7% | −2.7% |

**The experimental model is better in all 7 years, on both MAE and RMSE** (average MAE −2.7%).
Years 2019–2022 were not part of the overlap study that suggested this experiment, so they are
independent confirmation.

### Groups within 2025 (does anything get worse?)
- **Flat types:** better for all 7 (3-room −1.6%, 4-room −4.5%, 5-room −1.8%, executive −0.3%).
- **Remaining-lease bands:** better in all 6 (from −0.4% for under 50 years to −5.2% for 90+).
- **Months:** better in all 12 months of 2025.
- **Towns:** better in 21 of 26. Worse in 5, by small amounts (e.g. Choa Chu Kang +1.6%,
  Bukit Timah +4.5% on only 54 sales).

## Interpretation

Remaining lease adds almost no information once the model knows the lease start year and the
sale date. Keeping both near-duplicate inputs probably spreads the model's decisions across two
similar inputs and adds noise. This is a likely explanation, not a proven one. The one known
data error (the Teban Gardens lease record) affects only one row and cannot explain an
improvement this consistent.

## Recommendation

**Removing remaining lease is genuinely beneficial.** The gain is modest (about 2.7%, or
roughly $800 less error per sale) but consistent: every validation year, both metrics, every
flat type and lease band, and a confidence interval that excludes zero. It also makes the model
simpler, with 8 inputs instead of 9.

**Proposed next steps (only with your approval):**
1. Make the experimental setup the selected model.
2. Retrain it on 2017–2025 (same method as Milestone 4).
3. Run the 2026 test **once** and report it next to the existing Milestone 4 result, without
   hiding either.
4. Regenerate the Milestone 5 explanations for the new model.

The prediction form in Milestone 6 would then ask for lease start year (known to owners) and
could still show the remaining lease as information.

Until then, the Milestone 4 model remains the selected model.
