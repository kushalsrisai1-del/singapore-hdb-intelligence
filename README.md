# Singapore HDB Intelligence

An end-to-end data science and machine learning project analysing Singapore's HDB resale
housing market with official open data from data.gov.sg.

> Work in progress. Milestone 2 (data engineering) is complete. The full README, with results,
> screenshots and the app, will be written in Milestone 7.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
python -m hdb.pipeline     # downloads ~85 MB of open data and builds data/processed/
pytest                     # runs the test suite (no network needed)
```

## Documentation

- [Project plan and key decisions](docs/project_plan.md)
- [Data sources and licence](docs/data_sources.md)
- [Data pipeline](docs/data_pipeline.md)

## Data licence

Contains information from the HDB Resale Flat Prices datasets, the HDB Resale Price Index and
the URA Master Plan 2019 Planning Area Boundary, accessed from data.gov.sg, which is made
available under the terms of the
[Singapore Open Data Licence version 1.0](https://data.gov.sg/open-data-licence).
This project is independent and not endorsed by any government agency.

## Code licence

MIT. See [LICENSE](LICENSE).
