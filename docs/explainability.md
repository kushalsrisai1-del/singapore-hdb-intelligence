# Explainable AI (Milestone 5)

Goal: help ordinary users understand **why** the selected model gives a particular price
estimate.

All numbers come from `python -m hdb.explain_report` (about 6 minutes, deterministic) and are
stored in `reports/xai/`. They describe the **currently selected model**: Gradient Boosting
with 8 inputs, adopted on 16 Dec 2026 (see [model_selection.md](model_selection.md)).
Explanations for the earlier 9-input Milestone 4 model, and this document's earlier version,
are archived in `reports/archive/xai_m4_9_inputs/`. Explaining a model never changes it.

```powershell
python -m hdb.explain_report                     # explanations, checks, experiments
streamlit run app/xai_app.py --server.port 8503  # "How the price is worked out" page
```

## 1. The model being explained

- **Model:** `models/selected/gradient_boosting_8_inputs.joblib`, trained on 2017–2025. It is
  loaded through `hdb.selection.load_selected()`, which checks it against its metadata.
- **Output:** the model predicts **log(price)**, which is converted back to SGD.
- **Inputs (8):** town, flat type, flat model, floor area, storey, lease start year, sale date
  (`time_index`) and the previous quarter's price index.

## 2. Custom exact SHAP implementation

### Why custom?
On the development machine, Windows Smart App Control blocked a SciPy file that the standard
`shap` library imports (`scipy/io/matlab/_mio_utils.pyd`), so `shap` could not be loaded. No
security settings, SciPy or scikit-learn versions were changed. With only 8 inputs, exact SHAP values can
be computed directly, so `shap` was uninstalled. It was never added to `requirements.txt`.

### What a SHAP value is
SHAP splits one estimate into a **contribution from each input**, measured against a baseline.

1. **Reference sample (background):** 100 random sales from 2017–2025 (fixed seed). The
   **baseline** is the model's average output for these flats: log price 13.1220, or
   **$499,842** in dollars (the geometric mean, i.e. the typical estimate).
2. **Combinations:** for each of the 2⁸ = **256** on/off combinations of inputs, the flat's own
   values are used for inputs that are "on" and each reference flat's values for the rest. The
   model's outputs are averaged. This is the value *v(S)* of combination *S*. (The 9-input
   model needed 512 combinations.)
3. **Shapley formula:** an input's SHAP value is the weighted average change in *v* when that
   input is switched on, over all combinations without it:
   weight = |S|! (M − |S| − 1)! / M!, with M = 8.
4. **Adds up exactly:** baseline + sum of all SHAP values = the model's output for that flat.

This is the **interventional (marginal) Shapley value**, the quantity the `shap` library's exact
explainer computes with a background dataset. The code (`src/hdb/explain.py`, `ExactShapley`)
works for any number of inputs up to 12.

### The log-price target
SHAP values add up on the **log scale**, the model's actual output. For people:
- **% effect** = exp(SHAP) − 1, e.g. a SHAP value of 0.10 is a ×1.105 factor, or +10.5%.
  This does not depend on the order in which effects are shown.
- **Dollar steps:** start at the baseline price and apply each factor in turn, largest effect
  first. Each step is the price after the factor minus the price before. The steps add up
  exactly to the estimate. Because effects multiply, the dollar amounts depend slightly on the
  order; the percentages do not.

### Verification (`tests/test_explain.py`)
| Check | Result |
|---|---|
| Linear function: SHAP = weight × (value − background mean) | Exact match |
| Product of two inputs: known closed-form answer | Exact match |
| Nonlinear function vs **brute force** over all 4! input orderings (textbook definition) | Match to 1e-12 |
| Unused input gets 0; symmetric inputs get equal values | Pass |
| Weight matrix: contributions sum to v(all) − v(none) | Pass |
| Selected model: explained output = `model.predict` | Exact (max difference $0.00) |
| Selected model: baseline + contributions = prediction | Max error **2.0 × 10⁻¹⁴** (log scale) over 300 flats |
| Dollar steps add up to estimate − baseline | Pass |

### Performance
- **Cost:** each flat needs 256 × 100 = 25,600 model evaluations, about **0.35–0.5 seconds**
  on this computer when it is otherwise idle. It is slower when other programs are busy; the
  latest report run measured 2.4 seconds per flat while three preview apps were running.
- **Speed-ups:** inputs are encoded once with the model's own fitted preprocessing, then the tree
  ensemble is called directly in large batches. The weights are precomputed once.
- **Dashboard:** the global sample (300 sales, about 2–12 minutes depending on load) is
  precomputed. Individual
  explanations are computed on demand and cached.

### Stability
With a different, larger reference sample (300 flats, other seed), effects changed by
**0.83 percentage points** on average for 20 flats. The most important input stayed the same
for **85%** of them.

## 3. Global feature importance

| Input | SHAP: typical effect on an estimate | Permutation (2025): MAE increase | Permutation (2017–2024 sample): MAE increase |
|---|---|---|---|
| Sale date | 25.8% | $0* | $55,410 |
| Town | 13.7% | $84,202 | $79,495 |
| Floor area | 12.4% | $86,575 | $73,296 |
| Lease start year | 10.0% | $57,711 | $47,133 |
| Flat type | 4.4% | $27,008 | $22,821 |
| Storey | 3.1% | $13,727 | $12,594 |
| Flat model | 2.7% | $16,802 | $15,731 |
| Price index (previous quarter) | 0.6% | $0* | $1,222 |

- **SHAP** (300 real 2026 sales, prices not used): how far each input typically moves an
  estimate away from the baseline.
- **Permutation importance:** shuffle one input and measure how much the error (MAE) grows.
  This uses the validation-stage model (trained on 2017–2024). Its 2025 MAE of $27,975.76
  matches the experiment exactly, which confirms it is the same model.
- **\*Why sale date shows $0 on 2025:** every 2025 date is later than the whole training
  period, so the trees treat all of them alike. Shuffling dates *within* 2025 therefore changes
  nothing. On a 2017–2024 sample, where dates differ by years, shuffling sale date raises the
  error by $55,410. (That sample was used in training, so it may slightly overstate inputs the
  model fits closely.)
- **Lease start year** became more important ($45,832 → $57,711 on 2025) because it now carries
  all the flat-age information that remaining lease used to share.
- **Overlapping inputs share credit.** Shuffled together, flat type + floor area raise the 2025
  error by $125,232, and sale date + price index raise the training-sample error by $58,050.

### Correlation is not importance, and neither is causation
- **Correlation** (Spearman, 2025): how strongly an input and price rise together on their
  own. Floor area 0.71, lease start year 0.44, storey 0.28, sale date **0.02**.
- **Importance:** how much *this model* relies on an input when all inputs are combined.
  Sale date has almost no correlation with price *within* 2025, yet it is the top SHAP input,
  because across 2017–2026 the market level changed a lot.
- **Neither proves cause.** Importance shows what the model uses to make estimates, not what
  makes real prices change. For example, "town" stands in for many things: location, amenities,
  flat age mix.

## 4. Direction of effects (SHAP summary)

![SHAP summary](../reports/xai/figures/02_shap_summary.png)

On 300 real 2026 sales (all compared with the 2017–2025 baseline):
- **Sale date:** pushes every 2026 estimate up by 19–30%. The 2026 market is higher than the
  2017–2025 average.
- **Floor area:** from −34% (small flats) to +40% (large flats).
- **Lease start year:** from −21% (older flats) to +30% (newer flats).
- **Storey:** from −6% (low floors) to +13% (high floors).
- For each numeric input above (except sale date, which barely varies within 2026), a higher
  value goes with a higher effect (correlation 0.96–0.99 within the sample).
- **Town (average effect in the sample):** from −15.9% (Choa Chu Kang) to +48.7% (Bukit Timah,
  only 1 sale in the sample). Towns with few sampled sales give rough averages.
- **Flat type:** 3-room −7.7%, 4-room −0.1%, 5-room +6.1%, executive +8.6% (average, after
  floor area is accounted for).

## 5. Individual explanations (worked examples, real 2026 sales)

![Waterfall](../reports/xai/figures/03_waterfall_example.png)

| Example | Actual | Estimate | Biggest factors (% effect) |
|---|---|---|---|
| Typical 4-room, Tampines (Jul 2026) | $665,000 | $652,368 | Sale date +26.0%, town +6.0%, lease start year −4.7%, floor area +3.0% |
| High-floor 4-room, Queenstown (Mar 2026) | $1,175,000 | $1,093,943 | Town +36.9%, sale date +21.9%, lease start year +19.6%, storey +14.7%, floor area −12.4% |
| Older 3-room, short lease (Jan 2026) | $362,000 | $382,537 | Floor area −26.1%, sale date +24.4%, town +16.8%, lease start year −14.5% |
| New Bedok flat, lease start 2022 (May 2026) | $1,090,000 | $930,219 | Sale date +26.0%, lease start year +25.1%, town +13.1%, storey +4.9% |

**How to read the Tampines example:**
- **Starting point:** $499,842 (average estimate for the reference flats).
- **Raised the estimate:** sale date in July 2026 (+$129,748), Tampines (+$37,544), 104 sqm
  floor area (+$19,223), storey (+$3,686), price index (+$3,502).
- **Lowered the estimate:** lease start 1984 (−$31,686), Model A flat model (−$8,101),
  flat type (−$1,391).
- **Final estimate:** $652,368. The actual price was $665,000 (estimate 1.9% lower). The 9-input
  model estimated $646,554.

These amounts describe how **the model** built its estimate, compared with an average reference
flat. They are **not** guaranteed real-world price differences: renovating, moving floor or
changing any feature in reality would not necessarily change the price by these amounts.

## 6. Overlapping inputs

### How much do they overlap?
- **Remaining lease vs lease start year:** remaining lease can be calculated from lease start
  year and sale date with **R² = 0.9996** (average gap 0.25 years). This led to removing it
  (see [experiment_remaining_lease.md](experiment_remaining_lease.md)).
- **Flat type vs floor area:** a simple rule using only floor area identifies the flat type for
  **96.3%** of 2025 sales (43.2% by always guessing the most common type). Typical ranges barely
  overlap (e.g. 3-room 59–81 sqm, 4-room 84–106 sqm, 5th–95th percentile).

### Re-check for the selected model (validation years only; 2026 never used)

| Input set | 2023 MAE | 2024 MAE | 2025 MAE | Average change vs selected |
|---|---|---|---|---|
| **Selected (8 inputs)** | $26,932 | $36,138 | $27,976 | (reference) |
| Plus remaining lease (as in Milestone 4) | $27,989 | $36,169 | $28,737 | +2.2% (worse in all 3 years) |
| Without flat type | $26,869 | $35,843 | $28,138 | −0.2% (mixed: better 2023–2024, worse 2025) |
| Without lease start year | $31,593 | $40,484 | $34,775 | **+17.9%** (worse in all 3 years) |

The "plus remaining lease" row differs by up to 0.15% from the Milestone 4 figures
($28,027 / $36,225 / $28,760). The only difference is the order of the input columns, which
changes how the trees break ties between equally good splits. This shows the small run-to-run
noise that comes from the setup alone.

**Conclusions:**
- **Lease start year** is now the model's only flat-age input, and removing it costs 18%.
  Keep it.
- **Flat type:** removing it gives mixed, very small changes (−0.2% on average). Not worth
  changing; it also makes explanations easier to read.
- **No further input removals are recommended.**

## 7. Model limitations

- **Very new flats:** the training data has no flats with a lease start after 2021. Tree models
  cannot extend a pattern beyond the values they have seen, so a 2022 flat is treated like the
  newest flats the model knows. Example: a new Bedok flat (lease start 2022) sold for
  $1,090,000 and was estimated at $930,219 (−15%). On the 2026 test, the 299 flats with a lease
  start after 2021 were under-estimated by about $75,000 on average. Removing remaining lease
  did not change this.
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
  - Results depend on the chosen reference sample (stability checked: 0.83 percentage points).
  - Overlapping inputs (flat type and floor area) share credit in ways that are not unique.
  - Exact enumeration is practical only because there are few inputs: cost doubles with each
    extra input.

## 8. Saved outputs (`reports/xai/`)

| File | Contents |
|---|---|
| `xai_summary.json` | Model explained, checks, benchmark, stability, overlap statistics |
| `shap_values_2026_sample.parquet` | SHAP values for 300 sales with inputs, estimate and actual price |
| `background.parquet` | The 100 reference flats |
| `global_importance_shap.csv` | Mean absolute SHAP per input |
| `permutation_importance_2025.csv`, `permutation_importance_train_sample.csv` | Permutation importance |
| `correlation_vs_importance.csv` | Correlation with price for each numeric input |
| `category_effect_*.csv` | Average SHAP effect by town, flat type, flat model |
| `overlap_experiments.csv`, `floor_area_by_flat_type.csv` | Overlapping-input re-check |
| `examples.json` | Worked examples with step-by-step breakdown |
| `figures/*.png` | Importance, SHAP summary, waterfall, overlap charts |
