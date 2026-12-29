# Data Pipeline (Milestone 2)

## How to run

```powershell
python -m hdb.pipeline                  # download missing files, then process
python -m hdb.pipeline --skip-download  # offline: process existing raw files
python -m hdb.pipeline --check-updates  # re-download datasets updated at source
python -m hdb.pipeline --force-download # re-download everything
```

Logs go to the console and to `logs/pipeline.log`.

## Steps

```
data.gov.sg ──ingest.py──> data/raw/*.csv, *.geojson + manifest.json
            ──clean.py───> one standardised table (all 5 resale files)
            ──validate.py> errors stop the run; warnings go to the report
            ──summaries.py> small summary tables, checked against the sales
            ──pipeline.py> data/processed/*.parquet, reports/data_quality.json
```

| Module | Job |
|---|---|
| `config.py` | Paths and the list of datasets (official IDs) |
| `ingest.py` | Download with rate limiting, retries, safe file writes and a manifest |
| `clean.py` | Type conversion, standardisation, derived columns |
| `validate.py` | Quality rules, coverage and lease-accuracy reports |
| `summaries.py` | Small tables for the light pages (below) |
| `pipeline.py` | Runs everything from the command line |

## Engineering decisions

- **Read everything as text first.** Types are converted explicitly, so a strange value
  becomes a visible missing value and fails validation. It is never silently guessed.
- **Safe writes.** Files are written to a temporary `.part` file and renamed only when complete.
  A crash never leaves a half-written file that looks valid.
- **Manifest with checksums.** Records exactly which version of each file was used, so
  results can be reproduced and changes at the source can be detected.
- **Errors vs warnings.** Impossible data (missing price, negative area, unknown flat type,
  future month) stops the pipeline. Unusual but possible data is kept and counted, because
  deleting it would hide information. Outliers are examined in Milestone 3.
- **Duplicates are kept, not deleted.** Two identical flats in one block can sell in the same
  month at the same price. Exact duplicates are flagged in `is_exact_duplicate`.
- **One combined table.** All years are stored together, with `source_dataset` and
  `date_basis` columns, so any analysis can filter or compare periods.

## Remaining lease

- **Official** (2015 onwards): parsed from HDB's text. 2015–2016 values are whole years
  (e.g. `70`). From 2017 they include months (e.g. `61 years 04 months`).
- **Estimated** (before 2015): `99 − (transaction date − lease start)`. Only the lease start
  *year* is published, so the lease is assumed to start mid-year.
- **How good is the estimate?** Checked against official values from 2017 onwards
  (246,901 rows): mean error −0.001 years, mean absolute error 0.25 years,
  95% of rows within 0.5 years. A January start assumption was biased by about −0.5 years,
  which is why mid-year was chosen. Against 2015–2016 official values the estimate is
  about +0.5 years higher, because HDB rounded those down to whole years.
- Column `remaining_lease_source` marks each row as `official` or `estimated`.
  `remaining_lease_estimate_years` holds the estimate for every row, for comparison.

## Processed table: `data/processed/resale.parquet`

| Column | Meaning |
|---|---|
| `month`, `year`, `month_num` | Transaction month (approval or registration, see `date_basis`) |
| `town`, `flat_type`, `flat_model` | Standardised upper-case categories |
| `block`, `street_name` | Address (no unit number in the source) |
| `storey_range`, `storey_lower`, `storey_upper`, `storey_mid` | Floor band as text and numbers |
| `floor_area_sqm` | Floor area in square metres |
| `lease_commence_year` | Year the 99-year lease started |
| `remaining_lease_years` | Official value if available, otherwise the estimate |
| `remaining_lease_source` | `official` or `estimated` |
| `remaining_lease_estimate_years` | Estimate for every row (used to check accuracy) |
| `flat_age_years` | Transaction year − lease start year |
| `resale_price` | Price in SGD (nominal, not adjusted for inflation) |
| `price_per_sqm` | `resale_price / floor_area_sqm` |
| `date_basis` | `approval` (before Mar 2012) or `registration` |
| `source_dataset` | Which of the 5 source files the row came from |
| `is_partial_month` | Month still being registered by HDB at build time |
| `is_exact_duplicate` | Same as an earlier row in every field |

## Summary files

Home, Estimate a price, What can I afford?, Lease left on a flat and Million-dollar flats read
these instead of the full sales table, which keeps the app's memory use low. The partial month is always left out.

| File in `data/processed/` | One row per | Used by |
|---|---|---|
| `summary_affordability.parquet` | Town, flat type and $5,000 price band, last 12 complete months. Budgets move in the same steps, so counts are exact | Home, What can I afford? |
| `summary_lease.parquet` | Flat type (or all) and remaining-lease band, 2017 onwards | Lease left on a flat |
| `summary_million.parquet` | Month and town, from the first year with a sale of $1,000,000 or more | Million-dollar flats |
| `summary_monthly.parquet` | Month and flat type (or all), 2017 onwards | Home, Price trends |
| `summary_yearly.parquet` | Year, town and flat type, from 1990 | Home (price trend card) |
| `summary_recent.parquet` | Sale in the last 12 complete months, with the 10 columns shown | Home, Estimate a price (similar sales) |
| `summary_form.parquet` | Choice or typical value in the estimator's form, by flat type | Home, Estimate a price |

**Checks on every build:** the totals must equal the sales table and no partial month may be
included. If not, the build stops before any file is written.

**Lease method:** a least-squares fit on log price per sqm. Each sale is compared only with sales
in the same town, flat type and quarter, and the fit also allows for floor level and log floor
area. The reference is flats with 90 or more years left. Bands with fewer than 30 sales are left
empty. It compares different flats, so it is a pattern, not proof or a forecast. This is an
analysis step; it does not touch the price model.

To rebuild only these files from the data on disk: `python -m hdb.summaries`.

## Results of the first full run (15 Dec 2026)

- **993,104** transactions, Jan 1990 – Dec 2026. No months are missing.
- Validation passed with no errors.
- **2026 coverage:** 24,835 rows, Jan–Dec. December 2026 is partial (935 rows, versus about
  2,100–2,200 in each earlier month of 2026), so it is flagged with `is_partial_month`.
- Resale Price Index: 1990-Q1 to 2026-Q3 (Q4 2026 is not published yet).

| Warning | Rows | Comment |
|---|---|---|
| Exact duplicate rows | 2,017 | Kept and flagged |
| Remaining lease outside 0–99 years | 109 | Estimated rows sold in the lease start year or earlier |
| Sold before lease start year | 51 | All in 1990–2012 (approval-date data) |
| Floor area outside 25–300 sqm | 2 | 307 sqm (1997) and 366.7 sqm (2024). Review in Milestone 3 |
| Official lease differs from estimate by over 2 years | 1 | Likely a source data error. Review in Milestone 3 |

The full report is in `reports/data_quality.json`.

## Known data limitations

- The date basis changes in March 2012 (approval date before, registration date after).
- Storey bands are 5 floors wide in 2012–2014 and 3 floors in other periods.
- Prices are nominal (not adjusted for inflation).
- The source has no exact unit, floor number or coordinates.
