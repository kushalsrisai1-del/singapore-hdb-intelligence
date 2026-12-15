# Data Sources

All data comes from [data.gov.sg](https://data.gov.sg) and is used under the
[Singapore Open Data Licence version 1.0](https://data.gov.sg/open-data-licence).
This project is independent and is not endorsed by HDB, URA or any government agency.

Exact download dates, the source's "last updated" date, record counts and SHA-256 checksums
for every file are recorded in `data/raw/manifest.json` (created by the pipeline) and copied
to `reports/data_quality.json`.

## Resale transactions (Housing & Development Board)

Collection: [Resale Flat Prices](https://data.gov.sg/collections/189). Updated monthly.

| Local file | Dataset ID | Period | Date basis |
|---|---|---|---|
| `resale_1990_1999.csv` | `d_ebc5ab87086db484f88045b47411ebc5` | Jan 1990 – Dec 1999 | Approval date |
| `resale_2000_2012feb.csv` | `d_43f493c6c50d54243cc1eab0df142d6a` | Jan 2000 – Feb 2012 | Approval date |
| `resale_2012mar_2014.csv` | `d_2d5ff9ea31397b66239f245f57751537` | Mar 2012 – Dec 2014 | Registration date |
| `resale_2015_2016.csv` | `d_ea9ed51da2787afaf8e51f827c304208` | Jan 2015 – Dec 2016 | Registration date |
| `resale_2017_onwards.csv` | `d_8b84c4ee58e3cfc0ece0d773c8ca6abc` | Jan 2017 – latest | Registration date |

Columns: `month, town, flat_type, block, street_name, storey_range, floor_area_sqm, flat_model,
lease_commence_date, resale_price`, plus `remaining_lease` from 2015.

## Supporting datasets

| Local file | Dataset ID | Publisher | Use |
|---|---|---|---|
| `resale_price_index.csv` | `d_14f63e595975691e7c24a27ae4c07c79` | HDB | Quarterly price index (1Q2009 = 100) |
| `planning_area_boundary_2019.geojson` | `d_4765db0e87b9c86336792efe8a1f7a66` | URA | Planning area map boundaries (55 areas) |

## Attribution notice

> Contains information from the HDB Resale Flat Prices datasets, the HDB Resale Price Index
> and the URA Master Plan 2019 Planning Area Boundary, accessed from data.gov.sg, which is
> made available under the terms of the
> [Singapore Open Data Licence version 1.0](https://data.gov.sg/open-data-licence).

## Access notes

- No API key is needed. The pipeline waits between requests and retries if rate-limited.
- Raw and processed data files are **not** committed to Git. Run the pipeline to rebuild them.
