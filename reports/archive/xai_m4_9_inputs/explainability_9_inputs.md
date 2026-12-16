# Explainable AI (Milestone 5)

Goal: help ordinary users understand **why** the selected Gradient Boosting model gives a
particular price estimate.

All numbers come from `python -m hdb.explain_report` (about 6 minutes, deterministic) and are
stored in `reports/xai/`. **The trained model was not changed.** Its Milestone 4 results are
unchanged.

```powershell
python -m hdb.explain_report                     # explanations, checks, experiments
streamlit run app/xai_app.py --server.port 8503  # XAI preview
```

## 1. The model being explained

- **Model:** Gradient Boosting (`models/gradient_boosting.joblib`), trained on 2017–2025.
- **Output:** the model predicts **log(price)**, which is converted back to SGD.
- **Inputs (9):** town, flat type, flat model, floor area, storey, remaining lease,
  lease start year, sale date (`time_index`) and the previous quarter's price index.

## 2. Custom exact SHAP implementation

### Why custom?
The standard `shap` library could not be loaded on the development machine. Windows Smart App
Control blocked a SciPy file that `shap` imports (`scipy/io/matlab/_mio_utils.pyd`). We did not
change any security settings, SciPy or scikit-learn. With only 9 inputs, exact SHAP values can
be computed directly, so `shap` was uninstalled. It was never added to `requirements.txt`.

### What a SHAP value is
SHAP splits one estimate into a **contribution from each input**, measured against a baseline.

1. **Reference sample (background):** 100 random sales from 2017–2025 (fixed seed). The
   **baseline** is the model's average output for these flats: log price 13.1216, or
   **$499,639** in dollars (the geometric mean, i.e. the typical estimate).
2. **Combinations:** for each of the 2⁹ = **512** on/off combinations of inputs, the flat's own
   values are used for inputs that are "on" and each reference flat's values for the rest. The
   model's outputs are averaged. This is the value *v(S)* of combination *S*.
3. **Shapley formula:** an input's SHAP value is the weighted average change in *v* when that
   input is switched on, over all combinations without it:
   weight = |S|! (9 − |S| − 1)! / 9!.
4. **Adds up exactly:** baseline + sum of all SHAP values = the model's output for that flat.

This is the **interventional (marginal) Shapley value**, the quantity the `shap` library's exact
explainer computes with a background dataset. The code is in `src/hdb/explain.py`
(`ExactShapley`, `ModelExplainer`).

### The log-price target
SHAP values add up on the **log scale**, the model's actual output. For people:
- **% effect** = exp(SHAP) − 1, e.g. a SHAP value of 0.10 is a ×1.105 factor, or +10.5%.
  This does not depend on the order in which effects are shown.
- **Dollar steps:** start at the baseline price and apply each factor in turn, largest effect
  first. Each step is the price after the factor minus the price before. The steps add up
  exactly to the estimate. Because effects multiply, the dollar amounts depend slightly on the
  order; the percentages do not.

### Verification (`tests/test_explain.py`, 10 tests)
| Check | Result |
|---|---|
| Linear function: SHAP = weight × (value − background mean) | Exact match |
| Product of two inputs: known closed-form answer | Exact match |
| Nonlinear function vs **brute force** over all 4! input orderings (textbook definition) | Match to 1e-12 |
| Unused input gets 0; symmetric inputs get equal values | Pass |
| Weight matrix: contributions sum to v(all) − v(none) | Pass |
| Real model: explained output = `model.predict` | Exact (max difference $0.00) |
| Real model: baseline + contributions = prediction | Max error **3.2 × 10⁻¹⁴** (log scale) over 300 flats |
| Dollar steps add up to estimate − baseline | Pass |

### Performance
- **Cost:** each flat needs 512 × 100 = 51,200 model evaluations, about **0.57 seconds**.
- **Speed-ups:** inputs are encoded once with the model's own fitted preprocessing, then the
  tree ensemble is called directly in large batches. The 512 weights are precomputed once.
- **Dashboard:** the global SHAP sample (300 sales, about 3 minutes) is precomputed and saved.
  Individual explanations in the preview are computed on demand and cached, so repeat views are
  instant.

### Stability
With a different, larger reference sample (300 flats, other seed), effects changed by
**0.78 percentage points** on average for 20 flats. The most important input stayed the same
for **95%** of them.

## 3. Global feature importance

Two methods, which answer different questions:

| Input | SHAP: typical effect on an estimate | Permutation (2025): MAE increase | Permutation (2017–2024 sample): MAE increase |
|---|---|---|---|
| Sale date | 26.3% | $0* | $55,966 |
| Town | 13.6% | $83,260 | $79,675 |
| Floor area | 12.4% | $86,844 | $73,504 |
| Lease start year | 8.3% | $45,832 | $37,524 |
| Flat type | 4.5% | $27,954 | $23,438 |
| Storey | 3.1% | $13,430 | $12,600 |
| Flat model | 2.7% | $16,321 | $15,812 |
| Remaining lease | 1.6% | $7,244 | $6,769 |
| Price index (previous quarter) | 0.6% | $0* | $1,274 |

- **SHAP** (300 real 2026 sales, prices not used): how far each input typically moves an
  estimate away from the baseline.
- **Permutation importance:** shuffle one input and measure how much the error (MAE) grows.
  This uses the validation-stage model (trained on 2017–2024). Its 2025 MAE of $28,759.62
  matches Milestone 4 exactly, which confirms it is the same model.
- **\*Why sale date shows $0 on 2025:** every 2025 date is later than the whole training
  period, so the trees treat all of them alike. Shuffling dates *within* 2025 therefore changes
  nothing. On a 2017–2024 sample, where dates differ by years, shuffling sale date raises the
  error by $55,966. (That sample was used in training, so it may slightly overstate inputs the
  model fits closely.)
- **Overlapping inputs share credit.** Shuffled together, sale date + price index raise the
  error by $58,944 (training sample). Lease start + remaining lease raise it by $58,351
  (2025), and flat type + floor area by $124,760 (2025). Each pair matters more together than
  either alone.

### Correlation is not importance, and neither is causation
- **Correlation** (Spearman, 2025): how strongly an input and price rise together on their
  own. Floor area 0.71, remaining lease 0.44, storey 0.28, sale date **0.02**.
- **Importance:** how much *this model* relies on an input when all inputs are combined.
  Sale date has almost no correlation with price *within* 2025, yet it is the top SHAP input,
  because across 2017–2026 the market level changed a lot.
- **Neither proves cause.** Importance shows what the model uses to make estimates, not what
  makes real prices change. For example, "town" stands in for many things: location, amenities,
  flat age mix.

## 4. Direction of effects (SHAP summary)

![SHAP summary](../reports/xai/figures/02_shap_summary.png)

On 300 real 2026 sales (all compared with the 2017–2025 baseline):
- **Sale date:** pushes every 2026 estimate up by 19–30%. The 2026 market is higher than
  the 2017–2025 average.
- **Floor area:** from −34% (small flats) to +40% (large flats).
- **Lease start year:** from −17% (older flats) to +26% (newer flats).
- **Storey:** from −6% (low floors) to +13% (high floors).
- For each numeric input above (except sale date, which barely varies within 2026), a higher
  value goes with a higher effect (correlation 0.95–0.99 within the sample).
- **Town (average effect in the sample):** from about −16% (Choa Chu Kang) to about +48%
  (Bukit Timah, only 1 sale in the sample). Towns with few sampled sales give rough averages.
- **Flat type:** 3-room −8.3%, 4-room +0.3%, 5-room +5.9%, executive +8.5% (average, after
  floor area is accounted for).

## 5. Individual explanations (worked examples, real 2026 sales)

![Waterfall](../reports/xai/figures/03_waterfall_example.png)

| Example | Actual | Estimate | Biggest factors (% effect) |
|---|---|---|---|
| Typical 4-room, Tampines (Jul 2026) | $665,000 | $646,554 | Sale date +26.7%, town +5.9%, lease start year −4.1%, floor area +2.8% |
| High-floor 4-room, Queenstown (Mar 2026) | $1,175,000 | $1,090,591 | Town +38.4%, sale date +22.5%, lease start year +16.0%, floor area −12.3% |
| Older 3-room, short lease (Jan 2026) | $362,000 | $378,625 | Floor area −26.0%, sale date +24.9%, town +16.3%, lease start year −12.0% |
| New Bedok flat, lease start 2022 (May 2026) | $1,090,000 | $927,572 | Sale date +25.1%, lease start year +23.0%, town +13.6%, storey +4.7% |

**How to read the Tampines example:**
- **Starting point:** $499,639 (average estimate for the reference flats).
- **Raised the estimate:** sale date in July 2026 (+$133,604), Tampines (+$37,276), 104 sqm
  floor area (+$17,948), price index, storey.
- **Lowered the estimate:** lease start 1984 (−$27,584), 57.3 years of lease left (−$13,239),
  Model A flat model (−$9,373), flat type (−$28).
- **Final estimate:** $646,554. The actual price was $665,000 (estimate 2.8% lower).

These amounts describe how **the model** built its estimate, compared with an average reference
flat. They are **not** guaranteed real-world price differences: renovating, moving floor or
changing any feature in reality would not necessarily change the price by these amounts.

## 6. Overlapping inputs

### How much do they overlap?
- **Remaining lease vs lease start year:** remaining lease can be calculated from lease start
  year and sale date with **R² = 0.9996** (average gap 0.25 years). They carry almost the same
  information.
- **Flat type vs floor area:** a simple rule using only floor area identifies the flat type for
  **96.3%** of 2025 sales (43.2% by always guessing the most common type). Typical ranges barely
  overlap (e.g. 3-room 59–81 sqm, 4-room 84–106 sqm, 5th–95th percentile).

### Does removing one help? (validation years only; 2026 test never used)
Same selected setup, trained on all years before each validation year:

| Input set | 2023 MAE | 2024 MAE | 2025 MAE | Average change |
|---|---|---|---|---|
| Original (9 inputs) | $28,027 | $36,225 | $28,760 | (reference) |
| Without remaining lease | $26,932 | $36,138 | $27,976 | **−2.3%** (better in all 3 years) |
| Without flat type | $28,038 | $35,921 | $28,780 | −0.2% (mixed, negligible) |
| Without lease start year | $30,397 | $38,599 | $32,570 | **+9.4%** (worse in all 3 years) |

RMSE moves the same way: without remaining lease, it is lower in all three years.

### Recommendation (no change made)
- **Remaining lease:** removing it gives a small but **consistent** improvement (2.3% on
  average, every year, both MAE and RMSE). It is justified as a candidate change. The likely
  reason: given lease start year and sale date, remaining lease adds almost nothing new, and the
  split between two near-identical inputs adds noise. If you approve, the model would be
  retrained on 2017–2025 without remaining lease, and the 2026 test reported **once**, alongside
  the current result. The prediction form would then ask for lease start year, which users
  know.
  **Follow-up:** a controlled experiment confirmed this (better in all 7 years 2019–2025).
  See [experiment_remaining_lease.md](experiment_remaining_lease.md).
- **Flat type:** keep it. Removing it changes accuracy by less than 1%, in mixed directions,
  and it makes explanations easier to read.
- **Lease start year:** keep it. Removing it makes the model clearly worse.

## 7. Model limitations

- **Very new flats:** the training data has no flats with a lease start after 2021. Tree models
  cannot extend a pattern beyond the values they have seen, so a 2022 flat is treated like the
  newest flats the model knows. Example: a new Bedok flat (lease start 2022) sold for
  $1,090,000 and was estimated at $927,572 (−15%). Similar 2026 Bedok blocks were under-estimated
  by about 25% (Milestone 4).
- **Rare or unusual flats:** terrace, multi-generation, 1-room and special flat models have few
  sales, so the model has little to learn from and errors are larger.
- **Changing market conditions:** the model learns the market level from past sales, the sale
  date and last quarter's index. When prices turn quickly, estimates lag behind. In fast-rising
  years (2021, 2022, 2024) it estimated too low.
- **Not an official valuation:** an estimate summarises similar past sales. It does not see
  condition, renovation, view, facing, exact location within the town or nearby amenities, which
  a professional valuation considers. HDB's own valuation process is separate.
- **About the explanations:**
  - SHAP explains the model, not the market.
  - Results depend on the chosen reference sample (stability checked: 0.78 percentage points).
  - Overlapping inputs share credit in ways that are not unique.
  - Exact enumeration is practical only because there are few inputs: cost doubles with each
    extra input.

## 8. Saved outputs (`reports/xai/`)

| File | Contents |
|---|---|
| `xai_summary.json` | Checks, benchmark, stability, overlap statistics |
| `shap_values_2026_sample.parquet` | SHAP values for 300 sales with inputs, estimate and actual price |
| `background.parquet` | The 100 reference flats |
| `global_importance_shap.csv` | Mean absolute SHAP per input |
| `permutation_importance_2025.csv`, `permutation_importance_train_sample.csv` | Permutation importance |
| `correlation_vs_importance.csv` | Correlation with price for each numeric input |
| `category_effect_*.csv` | Average SHAP effect by town, flat type, flat model |
| `overlap_experiments.csv`, `floor_area_by_flat_type.csv` | Overlapping-input study |
| `examples.json` | Worked examples with step-by-step breakdown |
| `figures/*.png` | Importance, SHAP summary, waterfall, overlap charts |
