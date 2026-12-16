# Model Management and Safe Retraining (design)

**Current production model:** Gradient Boosting, 8 inputs
(`models/selected/gradient_boosting_8_inputs.joblib`, described by
`reports/selected_model/metadata.json`). It is **not** retrained automatically. This document
describes how a future retraining should be done; none of it runs on a schedule.

## Principles

1. **Separate from data ingestion.** The data-update workflow never trains models. Retraining
   is a manual, deliberate step (a separate workflow run by hand, or done locally).
2. **Never select on test data.** Every candidate is compared on a *validation* year. The
   newest complete year is kept as an untouched test, used **once** after selection (the same
   discipline as Milestone 4).
3. **Promotion only after passing checks**, and only by a reviewed change (pull request).
4. **Rollback is always possible.** Old models and their metadata are never deleted.

## Process

```mermaid
flowchart LR
    T["Manual trigger\n(e.g. once a year)"] --> R["Train candidate\nsame method, new data"]
    R --> V["Validate on latest complete\nvalidation year vs current model\n(same split, same metric)"]
    V -->|worse or unstable| X["Reject; keep current model"]
    V -->|better and consistent| H["One-time test on the\nheld-out newest year"]
    H --> P["Pull request: new model file\n+ metadata + comparison report"]
    P -->|approved| M["Merge = promotion\n(app redeploys)"]
    M -.->|problem found| B["Rollback: revert the\nmetadata to the previous model"]
```

### Example split, when 2027 data is complete
Train 2017–2025, validate on 2026, select; then retrain on 2017–2026 and test **once** on 2027.
The 2026 test of the current model must not be reused to pick the new one.

### Promotion checklist (all required)
- Validation MAE and RMSE better than the current model on the same validation year, and not
  worse in the year-by-year backtest.
- Same leakage protections: time split; price index lagged by at least one quarter; no
  price-derived inputs.
- `load_selected()` passes: inputs and order match the metadata.
- Full test suite, Ruff, Bandit and pip-audit pass in CI.
- Explanations regenerated (`python -m hdb.explain_report`), and the SHAP additivity check
  passes.
- `docs/model_selection.md` updated with the decision and results.

### Storage and rollback
- **Storage:** each promoted model goes in `models/selected/` with a new name (for example
  `gradient_boosting_2027.joblib`), and `reports/selected_model/metadata.json` points to it.
- **Previous models:** they stay in the repository and Git history, so rollback is one commit
  reverting the metadata (and file).
- **File size:** model files must stay well under GitHub's 100 MB limit (current: 4.8 MB).
  Large comparison models (e.g. the 222 MB Random Forest) stay out of Git.

### Safety guard already in place
`load_selected()` refuses a model whose inputs do not match its metadata, and refuses to load
any file outside the `models/` folder (model files can run code when loaded, so only trusted,
reviewed files from the repository are ever loaded).
