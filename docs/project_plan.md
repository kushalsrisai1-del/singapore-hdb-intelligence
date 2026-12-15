# Project Plan

Approved at the end of Milestone 1 (15 Dec 2026), with these corrections.

## Milestones

1. Research and architecture: **done**
2. Data engineering: **in review**
3. Exploratory data analysis
4. Machine learning
5. Explainable AI
6. Application development
7. Testing and documentation

Each milestone needs approval before the next one starts.

## Key decisions

| Topic | Decision |
|---|---|
| Storage | Parquet files in `data/processed/`. No SQLite for now. |
| Data scope | Analysis uses all years (1990 onwards). Machine learning uses 2017 onwards (consistent columns, official lease, 3-floor storey bands). |
| Remaining lease | Use HDB's official `remaining_lease` where available (2015 onwards). For older records, calculate an **estimate** from the transaction month and lease start year. The column `remaining_lease_source` marks every row as `official` or `estimated`. |
| Validation split | Time-based. Train on 2017–2024, validate on 2025, test on 2026. |
| 2026 | Treated as a **partial-year** test period. Months still being registered are flagged (`is_partial_month`). Coverage (months and rows) is reported in `reports/data_quality.json` and must be shown wherever 2026 results appear. |
| Resale Price Index | A supporting analysis feature first. It is added to the model only if an experiment shows it helps. If used, it must be **lagged** (previous quarter's value), because the current quarter's index is published only after the quarter ends. Using it unlagged would leak future information. |
| Baseline model | A simple baseline (e.g. median price per flat type and town from training data) is compared with Linear Regression, Random Forest, Gradient Boosting and XGBoost using MAE, RMSE and R². Results are also reported **by year and by flat type**. |
| Maps | Town level in v1 using URA 2019 planning area boundaries. Block-level location (OneMap, free account) is optional later. |
| Cost | Free and open-source only. |
