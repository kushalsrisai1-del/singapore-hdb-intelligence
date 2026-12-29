# Singapore HDB Intelligence

An end-to-end data science and machine learning project on Singapore's HDB resale housing
market. It covers:
- a reproducible data pipeline on official open data;
- statistical analysis;
- price models tested on years they never saw;
- exact SHAP explanations;
- a public web app with an explainable price estimator.

> **Live app:** [sg-hdb-intelligence.streamlit.app](https://sg-hdb-intelligence.streamlit.app)
> (free hosting: it may take a minute to wake up). See [docs/deployment.md](docs/deployment.md).

![Front page](docs/images/home.jpg)

*Estimates are statistical summaries of past sales, not official valuations.*

## Problem

About 25,000 HDB flats are resold every year. Buyers and sellers mostly see headline averages,
which mix very different flats and hide why one flat costs more than another. This project
asks:
- How has the resale market moved since 1990, and how do towns and flat types compare
  **fairly**?
- How accurately can a flat's resale price be estimated from public information, and how
  should that accuracy be measured **honestly**?
- **Why** does the model give a particular estimate, in words a non-specialist can follow?

## What it does

Nine main pages in plain words, plus About, Privacy and Terms. No login. There is a light and a
dark look, and layouts for laptops and phones.

| Menu | Page | Contents |
|---|---|---|
| | **Home** | A picture front page, then one screen of cards. Choose a town and flat type to see an estimate, town prices on a map, the price trend, what a budget buys and recent sales |
| Buying | **Estimate a price** | Enter a flat's details to get an estimate and a likely range, how each detail moved the price, how far to trust it, and up to 15 similar recent sales |
| Buying | **What can I afford?** | Enter a budget to see which towns and flat types fit, from the last 12 complete months of sales |
| Buying | **Compare towns** | Town ranking, prices by town and flat type, and a month-by-month chart you can zoom |
| Market | **Price trends** | Prices since 1990 by year, quarter or month, the latest month in brief, a town map, flat types and HDB's price index. Filter by year, flat type and town |
| Market | **Lease left on a flat** | How the price per square metre differs as fewer years are left, compared fairly |
| Market | **Million-dollar flats** | Flats resold for $1,000,000 or more: how many each year, and where |
| How it works | **How accurate is it?** | Five methods compared on real sales, with misses by town, flat type and year |
| How it works | **How the price is worked out** | Which details matter most, and a step-by-step explanation of any 2026 sale in the final test |

| Home, dark look | Estimate a price |
|---|---|
| ![Home cards in the dark look](docs/images/home-dark.jpg) | ![Estimate a price](docs/images/estimator.jpg) |
| **Price trends** | **How accurate is it?** |
| ![Price trends](docs/images/market.jpg) | ![Five methods compared on 2026 sales](docs/images/evaluation.jpg) |

![How the price is worked out](docs/images/explanations.jpg)

## Results

Model selected on 2025 validation data. Final test **once** on 2026 sales (Jan–Nov) that the
models never saw:

| Model | MAE | RMSE | R² | Within ±10% |
|---|---|---|---|---|
| Baseline (median of same town and flat type) | $86,269 | $129,666 | 0.655 | 54% |
| Linear Regression | $54,228 | $72,457 | 0.892 | 68% |
| Random Forest | $35,394 | $50,859 | 0.947 | 86% |
| Gradient Boosting, 9 inputs (Milestone 4) | $31,678 | $46,447 | 0.956 | 89% |
| **Gradient Boosting, 8 inputs (selected)** | **$31,221** | **$45,789** | **0.957** | **89%** |

The selected model's typical (median) error is 3.6% of the price, and it beats the baseline in
every year from 2019 to 2026. Remaining lease was removed after a controlled experiment showed
it repeats lease start year plus sale date (R² 0.9996). Removing it improved validation error
in all 7 years tested.

Key findings from the analysis:
- **Price cycles:** 1997 peak, −26% by 2002, ×2 to 2013, −12% to 2019, +57% to 2025. The
  median price per sqm has been about flat since mid-2025.
- **Like-for-like comparisons matter:** flat mix shifted strongly from 3-room to 4-room
  flats. Short-lease flats *look* expensive per sqm only because many are in central towns.
  Like for like, they sell about 7% below the typical flat of the same town, type and year.
  This is confounding. Against flats with 90+ years left (same town, type and quarter,
  allowing for floor and size), flats with under 50 years left sell about 39% lower per sqm.
  Part of that gap may come from age and design.
- **Most important inputs:** sale date (market level), town, floor area and lease start year.
  These are associations used by the model, not proof of cause.

## Architecture

```mermaid
flowchart TB
    subgraph DATA["Data pipeline"]
        direction LR
        G["data.gov.sg\nHDB resale (5 datasets)\nprice index · URA areas"] --> I["Ingest\nretries, rate limits,\nchecksums"] --> C["Clean + validate\n993k sales,\n1990–2026"] --> P[("Processed\nParquet")]
    end
    subgraph ML["Machine learning"]
        direction LR
        M["Models\ntime-based split,\nleakage checks"] --> S["Selected model\n8-input Gradient\nBoosting"] --> X["Exact SHAP\n(custom, verified)"]
    end
    subgraph APP["Streamlit app · 9 main pages including Home, no login"]
        direction LR
        A0["Home"] ~~~ A1["Estimate\na price"] ~~~ A6["What can I afford?\nLease left on a flat\nMillion-dollar flats"] ~~~ A2["Price\ntrends"] ~~~ A3["How accurate\nis it?"] ~~~ A4["How the price\nis worked out"] ~~~ A5["Compare\ntowns"]
    end
    subgraph GHA["GitHub Actions (automation)"]
        direction LR
        CI["CI · every push and pull request\nRuff, pytest, Bandit, pip-audit\nread-only: checks code and tests"] ~~~ U["Monthly data update\nre-runs the data pipeline in staging;\npublishes only if all checks pass;\nnever retrains the model"]
    end
    DATA -->|"training data"| ML
    DATA -->|"sales, trends"| APP
    ML -->|"model, explanations"| APP
```

- **Full sales table:** only Price trends and Compare towns use it.
- **Small summary files (about 0.3 MB in total):** used by Home, Estimate a price, What can I
  afford?, Lease left on a flat and Million-dollar flats. They are rebuilt and checked with every
  data update.
- **The selected 8-input model:** used by Home, Estimate a price and How the price is worked out.
- **Automation:** CI only reads the repository. The monthly update is the only automated job that
  changes data files.

## Methodology (summary)

1. **Data:** five official HDB resale datasets (1990 onwards), HDB Resale Price Index and URA
   planning areas, all from data.gov.sg.
   - Every column is converted explicitly; impossible values stop the pipeline; unusual records
     are kept and flagged.
   - Remaining lease is official where published (2015 onwards) and estimated before that
     (0.25-year average error).
2. **Analysis:** medians, partial months excluded, price per sqm, one-year snapshots and
   like-for-like comparisons (same town, flat type and year) to avoid misleading mixes.
3. **Modelling:**
   - Time-based split: train 2017–2024, validate 2025, test 2026.
   - Log-price target.
   - Price index used only from earlier, already-published quarters.
   - Encoders learned on training data only.
   - Audited for leakage; results reproducible to rounding noise.
4. **Explanations:** the `shap` library was blocked by Windows Smart App Control on the
   development machine, so exact SHAP values are computed directly over all 2⁸ input
   combinations. They are verified against
   closed-form results and a brute-force calculation, and add up to every prediction.
5. **App and automation:**
   - The app reads committed data only.
   - A monthly GitHub Actions job checks data.gov.sg, rebuilds and validates in a staging area,
     and publishes only if all safety checks pass.
   - The model is never retrained automatically.

## Limitations

- Estimates are statistical summaries of past sales, **not HDB valuations**.
- Location is known only at town level: no exact address, MRT distance, view, condition or
  renovation.
- Flats with a lease start after 2021 (newer than any training flat) are likely to be
  under-estimated. Rare flat types have few examples.
- The model reacts late to fast market turns (it under-estimated in 2021, 2022 and 2024).
- Prices are nominal. The date definition changes in March 2012 (approval to registration
  date).
- **Data freshness:** sales up to November 2026. December 2026 is still being registered by
  HDB, so it is flagged as partial and left out of trends and models. A monthly job adds new
  data only after validation. The model itself is not retrained automatically.
- **Hosting (free tier):** the app sleeps after 12 hours without visitors (first load then
  takes about a minute). Free memory limits mean very heavy simultaneous use could restart it.
  A lighter estimator-only version is ready as a fallback (see
  [deployment.md](docs/deployment.md)).

## Run it yourself (Windows PowerShell)

```powershell
git clone https://github.com/kushalsrisai1-del/singapore-hdb-intelligence.git
cd singapore-hdb-intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
streamlit run app/streamlit_app.py      # the full app, using the committed data and model
```

Rebuild everything from the official sources:
```powershell
python -m hdb.pipeline          # download ~85 MB, clean, validate (data/processed/)
python -m hdb.summaries         # only the small summary files (also part of the pipeline)
python -m hdb.eda_report        # analysis charts and tables (reports/)
python -m hdb.train             # model experiments and comparison (~5 min)
python -m hdb.selection         # selected 8-input model; the 2026 test runs once only
python -m hdb.explain_report    # SHAP explanations (~6 min)
python -m hdb.update            # check data.gov.sg for new data (safe, validated)
pytest                          # 293 tests, no network needed
```

## Project structure

```
app/            streamlit_app.py (entry and menu), one file per page, and shared
                files for charts, colours (light and dark), layout and wording;
                styles/ (page styles) and static/ (pictures)
src/hdb/        ingest, clean, validate, summaries, pipeline,
                update                                          (data)
                eda, eda_report, explorer, town_map             (analysis)
                features, models, evaluate, train, selection,
                model_results, experiment_remaining_lease       (machine learning)
                explain, explain_report                         (explainable AI)
                predict, estimator                              (prediction interface)
tests/          293 tests (unit, end-to-end, app workflow, leakage, SHAP, safe updates)
data/processed/ cleaned data used by the app (raw downloads are not committed)
models/selected/ the production model (4.8 MB)
reports/        quality reports, figures, model and explanation results
docs/           detailed documentation (below)
.github/        CI and monthly data-update workflows
```

## Documentation

| Topic | Document |
|---|---|
| Plan and key decisions | [project_plan.md](docs/project_plan.md) |
| Data sources and licence | [data_sources.md](docs/data_sources.md) |
| Data pipeline | [data_pipeline.md](docs/data_pipeline.md) |
| Analysis findings | [eda_findings.md](docs/eda_findings.md) |
| Compare towns (ECharts) | [echarts_page.md](docs/echarts_page.md) |
| Machine learning | [modelling.md](docs/modelling.md), [model_selection.md](docs/model_selection.md), [experiment_remaining_lease.md](docs/experiment_remaining_lease.md) |
| Explainable AI | [explainability.md](docs/explainability.md) |
| Prediction interface | [prediction_interface.md](docs/prediction_interface.md), [prediction_form_requirements.md](docs/prediction_form_requirements.md) |
| Deployment and automation | [deployment.md](docs/deployment.md), [data_updates.md](docs/data_updates.md), [model_management.md](docs/model_management.md) |
| Security audit | [security_audit.md](docs/security_audit.md) |

## Future improvements

- Block-level location (OneMap) and distance to MRT and amenities, the main remaining source
  of error.
- Prediction ranges tailored to each flat (e.g. quantile models) instead of one average range.
- A yearly retraining workflow following [model_management.md](docs/model_management.md).
- Inflation-adjusted views of long-run prices.

## Data and code licences

Contains information from the HDB Resale Flat Prices datasets, the HDB Resale Price Index and
the URA Master Plan 2019 Planning Area Boundary, accessed from data.gov.sg, which is made
available under the terms of the
[Singapore Open Data Licence version 1.0](https://data.gov.sg/open-data-licence).
This is an independent student project, not affiliated with or endorsed by HDB or any government
agency. Estimates are not official valuations.

Code: MIT licence, see [LICENSE](LICENSE).
