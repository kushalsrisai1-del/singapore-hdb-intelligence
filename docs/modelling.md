# Machine Learning: Price Prediction (Milestone 4)

> **Update (16 Dec 2026):** after Milestone 5, the selected model changed to the same Gradient
> Boosting setup **without remaining lease** (8 inputs). 2026 test MAE: $31,221 vs $31,678 for
> the 9-input model below. See [model_selection.md](model_selection.md). This document records
> the Milestone 4 process and results, which are kept unchanged.

All numbers come from the run on 15 Dec 2026 (`python -m hdb.train`, 4.6 minutes).
They are stored in `reports/ml/`. Re-running gives the same results (fixed random seed).

## How to reproduce

```powershell
python -m hdb.pipeline --skip-download   # if processed data is missing
python -m hdb.train                      # experiments, final models, reports
streamlit run app/ml_app.py --server.port 8502   # "How accurate is it?" page
```

## 1. Problem and approach

**Goal:** estimate the resale price of an HDB flat from its characteristics and sale date.
**Not a valuation:** predictions are estimates learned from past sales.

| Decision | Choice | Why (in simple terms) |
|---|---|---|
| Period | 2017 onwards | Consistent columns, official remaining lease, 3-floor storey bands (see EDA) |
| Split | Train 2017–2024 · validate 2025 · test 2026 (Jan–Nov) | Always predict the future from the past, like real use. A random split would let the model see future prices: that is leakage. |
| Partial month | Dec 2026 excluded | Still being registered, so not representative |
| Target | log(price), converted back to SGD | Prices are skewed; on a log scale errors act like percentages, so cheap and expensive flats are treated fairly |
| Selection | Lowest MAE on 2025 validation | Test data is used once only, at the end |
| Final models | Retrained on 2017–2025, then tested on 2026 | Uses all available history, without ever touching the test year |

Rows: train 196,982 · validation 25,084 · test 23,900.

## 2. Preventing data leakage

**Data leakage** means the model learns from information it would not have at prediction time.
It makes results look better than they will be in real use.

| Risk | Protection |
|---|---|
| Future prices in training | Time-based split; test year used once |
| Encoders/medians learned from test data | All encoders and baseline medians are fitted inside the pipeline on training data only |
| Inputs computed from the price | Price per sqm and like-for-like ratios are **not** inputs |
| Current-quarter price index | Only index values from **earlier** quarters (lag 1 or 2), which were already published |
| Partial month | Excluded everywhere |

Tests in `tests/test_features.py` check the index lag, the partial-month exclusion and the time
order of the splits.

### Caveat: when is the price index actually published?

HDB publishes each quarter's Resale Price Index in two steps:
- a **flash estimate** at or just after the end of the quarter, based on early data (e.g. the
  [1Q2026 flash](https://www.hdb.gov.sg/hdb-pulse/news/2026/1q2026-flash-rpi), dated
  31 March 2026);
- the **final figure** about three weeks later (e.g. for 2Q2021 the flash came out on
  1 July 2021 and the final figure on 23 July 2021, per the
  [HDB press release](https://www.hdb.gov.sg/cs/infoweb/about-us/news-and-publications/press-releases/01072021-Flash-Estimate-of-2nd-Quarter-2021-Resale-Price-Index)).

The dataset used here contains the **final** figures. So for sales in roughly the first three
weeks of a quarter, only the flash estimate of the previous quarter would really have been
available. The model used the final figure instead. In addition, the month in the data is the
**registration** month; the price is usually agreed a few weeks earlier.

**Impact:** small. The index does not leak any information about the sale's own quarter. Flash
and final figures are usually close, and the index improves Gradient Boosting by only 0.6%
(section 5). The stricter two-quarter lag, which is always fully published, was also tested.
**For the final application (Milestone 6):** use only the latest index actually published on
the day a prediction is made.

## 3. Models

| Model | How it works | Strengths | Weaknesses |
|---|---|---|---|
| **Baseline** | Median price of the same town and flat type over the last 12 months of training data | Simple, transparent; a bar every model must beat | Ignores size, storey, lease; cannot follow the market |
| **Linear Regression** | Adds up a fixed amount (on the log scale) for each input | Fast, easy to explain | Assumes straight-line effects; storey and lease effects are curved |
| **Random Forest** | Averages many decision trees, each trained on random samples | Captures curves and interactions | Cannot predict beyond the price levels it has seen; large file (222 MB) |
| **Gradient Boosting** (scikit-learn `HistGradientBoostingRegressor`) | Builds trees one after another, each fixing the previous errors | Most accurate here; handles categories natively; fast | Less transparent (Milestone 5 explains it); also cannot extrapolate trends on its own |

XGBoost was not added: scikit-learn's gradient boosting is the same family of model, and
avoiding an extra dependency keeps the project simpler.

## 4. Feature experiments (Gradient Boosting, validation 2025)

Inputs were added one at a time, then each was removed from the full set, to test what helps.

| Setup | MAE | R² |
|---|---|---|
| Core: town, flat type, floor area, storey, remaining lease | $95,219 | 0.635 |
| + flat model | $85,753 | 0.690 |
| + lease start year | $33,850 | 0.947 |
| + time index (months since Jan 2017) | $29,320 | 0.958 |
| + lagged price index as input | $29,153 | 0.959 |

**Why did lease start year help so much?** Without it, the model has no information about
*when* a sale happened, so it cannot learn that prices rose over time. Remaining lease and lease
start year together reveal the sale date. The time index provides that directly.

Removing one input at a time from the time-index set (MAE $29,320):

| Removed | MAE | Meaning |
|---|---|---|
| town | $61,487 | Location is the most important input |
| storey | $34,627 | Important |
| lease start year | $32,493 | Important |
| floor area | $31,544 | Useful |
| flat model | $29,594 | Small help |
| flat type | $28,997 | Slightly better without: redundant with floor area |
| remaining lease | $28,303 | Slightly better without: redundant with lease start year + date |

**Decision:** keep all inputs. The two "better without" results are small (1–3%), come from one
validation year, and both inputs are meaningful for users. Milestone 5 will examine them.

**Exact duplicates:** removing them from training changed MAE from $29,320 to $28,895 (1.5%).
They were kept (genuine sales; see EDA).

## 5. HDB Resale Price Index experiments

The index for a quarter is published after that quarter ends. A sale in quarter Q may therefore
only use the index from Q−1 (lag 1) or Q−2 (lag 2). Two ways of using it were tested:
- **As an input**: one more column.
- **Index-adjusted target**: the model learns price ÷ index (price relative to the market), and
  the prediction is multiplied by the latest published index.

Validation 2025 MAE:

| Setup | Linear | Random Forest | Gradient Boosting |
|---|---|---|---|
| No index (time index only) | $51,037 | $44,402 | $29,320 |
| Index lag 1 as input | $54,115 | $43,827 | **$29,153** |
| Index-adjusted target, lag 1 | **$50,040** | **$33,138** | $29,279 |
| Index-adjusted target, lag 2 | $54,039 | $35,565 | $31,953 |
| Index-adjusted lag 1 + time index | $50,042 | $34,854 | $30,445 |

**Findings:**
- The lagged index **helps**, most of all for Random Forest (−25%). Tree models cannot predict
  price levels beyond those seen in training. Scaling by the index lets them follow the market.
- For Gradient Boosting the gain is small (0.6%), because the time index already captures most of
  the trend.
- **Lag 1 beats lag 2** in every model: more recent market information is better.
- Index-adjusted models **over-predict** slightly in 2025 (bias +$11k to +$15k). The market
  flattened in mid-2025, but the lagged index still reflected the earlier rise.

## 6. Tuning and final setups (chosen on validation)

| Model | Chosen setup |
|---|---|
| Baseline | Town × flat type median, last 12 months |
| Linear Regression | Index-adjusted target, lag 1 |
| Random Forest | Index-adjusted target, lag 1; 150 trees, min 2 samples per leaf, 60% of inputs per split |
| Gradient Boosting | Index lag 1 as input; learning rate 0.05, 1,500 trees, 63 leaves |

## 7. Results

### Validation 2025 (models trained on 2017–2024)

| Model | MAE | RMSE | R² | Median error | Within ±10% |
|---|---|---|---|---|---|
| Baseline | $83,522 | $124,247 | 0.629 | 9.0% | 54.6% |
| Linear Regression | $50,040 | $66,545 | 0.894 | 6.3% | 70.8% |
| Random Forest | $32,059 | $45,437 | 0.950 | 3.8% | 88.8% |
| **Gradient Boosting** | **$28,760** | **$40,725** | **0.960** | **3.5%** | **92.9%** |

### Test 2026, Jan–Nov (models retrained on 2017–2025; evaluated once)

| Model | MAE | RMSE | R² | Median error | Within ±10% | Average bias |
|---|---|---|---|---|---|---|
| Baseline | $86,269 | $129,666 | 0.655 | 9.0% | 53.9% | −$14,511 |
| Linear Regression | $54,228 | $72,457 | 0.892 | 6.7% | 68.3% | +$14,500 |
| Random Forest | $35,394 | $50,859 | 0.947 | 4.1% | 85.8% | +$8,156 |
| **Gradient Boosting** | **$31,678** | **$46,447** | **0.956** | **3.6%** | **89.4%** | **+$2,422** |

**Gradient Boosting is the selected model.** On the 2026 test its MAE is 63% lower than the
baseline's. It explains 95.6% of the variation in prices, and 89% of its predictions are within
±10% of the actual price. Test error is a little higher than validation error, which is normal:
the test year is further from most of the training data.

### Performance across years (backtest)

The selected setup was trained on all years before each target year, then predicted that year:

| Year | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
|---|---|---|---|---|---|---|---|---|
| Gradient Boosting MAE | $25,954 | $25,560 | $37,677 | $35,599 | $28,027 | $36,225 | $28,760 | $31,678 |
| Gradient Boosting bias | −$237 | −$6,931 | −$30,080 | −$27,369 | −$14,122 | −$27,813 | −$11,747 | +$2,422 |
| Baseline MAE | $55,909 | $60,292 | $79,360 | $81,127 | $71,650 | $78,390 | $83,522 | $86,269 |

\*Jan–Nov. The model beats the baseline in every year. Errors are largest, and predictions too
low, in years when prices rose fast (2021, 2022, 2024). A model trained on the past cannot fully
anticipate a rising market. This is called **drift**.

## 8. Error analysis (test 2026, Gradient Boosting)

**By flat type:** median error 2.7–3.9% for the main types. Multi-generation (10 sales,
MAE $122,521) and 1-room (9 sales) are unreliable because they are rare.

**By town:** dollar errors are highest in expensive towns (Bishan $52,139, Bukit Merah
$49,470, Central Area $48,897). In percentage terms the hardest towns are Marine Parade (6.0%)
and Serangoon (5.2%); the easiest are Bukit Batok (2.7%) and Tampines (2.8%).

**By month:** MAE rises from $26,047 (Jan 2026) to $37,812–$38,589 (Oct–Nov 2026). The further
from the training data, the larger the error, which is drift again.

**Large errors (more than 20% off): 206 sales (0.9%).** 60% are over-predictions.
- **IMPROVED and STANDARD flat models** (older designs) are over-represented: IMPROVED is 47% of
  large errors but 25% of sales; STANDARD 8.7% vs 2.4%.
- **Bedok is 3.8× over-represented.** The cause is new blocks on Bedok South Road and Bedok North
  Drive with lease start 2022. Across all 94 such sales the typical (median) error was about
  17% too low; the 37 with large errors sold for about $1.1–1.6M and were about 25% too low.
  **The training data has no flats with a lease start after 2021** (the test data has 2022
  and 2023), so the model has never seen flats this new. Tree models cannot extrapolate to
  unseen values.
- Other large over-predictions (e.g. a 3-room flat that sold for $300,000 against $455,725
  predicted) may involve factors not in the data, such as condition, view, or unusual sale
  circumstances. The data cannot confirm the cause.

## 9. Limitations

- Location is known only at town level. There is no block position, MRT distance or amenities,
  and this is the main source of error within towns.
- There is no information on flat condition, renovation, view or facing.
- Rare flat types and very new flats (lease start after 2021) are poorly covered.
- Market drift: accuracy falls when prices move quickly after training ends.
- The test year is partial (Jan–Nov 2026).
- Evaluation is based on one validation year and one test year. The backtest gives a wider view.
- scikit-learn is pinned to 1.6.1 because newer builds were blocked by Windows Smart App Control
  on the development machine. 1.6.1 passes all tests.

## 10. Saved outputs

| File | Contents |
|---|---|
| `models/*.joblib` | Four final models (trained 2017–2025). Not committed to Git (Random Forest is 222 MB) |
| `reports/ml/model_comparison.csv`, `metrics.json` | Validation and test metrics for all models |
| `reports/ml/validation_experiments.csv` | Every feature, index and tuning experiment |
| `reports/ml/backtest_by_year.csv` | Year-by-year results |
| `reports/ml/predictions_*.parquet` | Every validation and test prediction, all models |
| `reports/ml/test_errors_*.csv` | Error analysis tables |
| `reports/ml/training_config.json` | Splits, chosen setups, data checksums, library versions |

## 11. Ideas for later (not done)

- Block-level location (OneMap, free account) and distance to MRT, which should reduce errors within towns.
- Prediction ranges (for example, likely range ±X%) instead of a single number.
- Retraining regularly as new months are published, to reduce drift.
