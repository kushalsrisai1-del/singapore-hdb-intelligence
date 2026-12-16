"""Project paths and the registry of source datasets.

Every dataset used by the project is listed here, with its official ID on data.gov.sg.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

MANIFEST_PATH = RAW_DIR / "manifest.json"

# Processed resale data is stored in two files. Sales before RESALE_SPLIT_YEAR never change,
# so regular updates only rewrite the smaller recent file (keeps the Git history small).
RESALE_SPLIT_YEAR = 2017
RESALE_HISTORY_FILE = "resale_history.parquet"
RESALE_RECENT_FILE = "resale_recent.parquet"

# Committed copies used by the deployed app and the automated update job.
DATA_MANIFEST_PATH = REPORTS_DIR / "data_manifest.json"
UPDATE_LOG_PATH = REPORTS_DIR / "data_updates.json"

# data.gov.sg API endpoints (public; no API key needed at our request volume)
API_METADATA_URL = "https://api-production.data.gov.sg/v2/public/api/datasets/{id}/metadata"
API_INITIATE_URL = "https://api-open.data.gov.sg/v1/public/api/datasets/{id}/initiate-download"
API_POLL_URL = "https://api-open.data.gov.sg/v1/public/api/datasets/{id}/poll-download"

LICENCE_NAME = "Singapore Open Data Licence version 1.0"
LICENCE_URL = "https://data.gov.sg/open-data-licence"

# HDB flats have 99-year leases. Used only to estimate remaining lease for older records.
HDB_LEASE_YEARS = 99


@dataclass(frozen=True)
class Dataset:
    key: str  # short local name, also the raw file name
    dataset_id: str  # official data.gov.sg ID
    title: str
    file_format: str  # "csv" or "geojson"
    date_basis: str | None = None  # resale data only: "approval" or "registration"

    @property
    def raw_path(self) -> Path:
        return RAW_DIR / f"{self.key}.{self.file_format}"

    @property
    def source_url(self) -> str:
        return f"https://data.gov.sg/datasets/{self.dataset_id}/view"


RESALE_DATASETS: tuple[Dataset, ...] = (
    Dataset("resale_1990_1999", "d_ebc5ab87086db484f88045b47411ebc5",
            "Resale Flat Prices (Based on Approval Date), 1990 - 1999", "csv", "approval"),
    Dataset("resale_2000_2012feb", "d_43f493c6c50d54243cc1eab0df142d6a",
            "Resale Flat Prices (Based on Approval Date), 2000 - Feb 2012", "csv", "approval"),
    Dataset("resale_2012mar_2014", "d_2d5ff9ea31397b66239f245f57751537",
            "Resale Flat Prices (Based on Registration Date), From Mar 2012 to Dec 2014",
            "csv", "registration"),
    Dataset("resale_2015_2016", "d_ea9ed51da2787afaf8e51f827c304208",
            "Resale Flat Prices (Based on Registration Date), From Jan 2015 to Dec 2016",
            "csv", "registration"),
    Dataset("resale_2017_onwards", "d_8b84c4ee58e3cfc0ece0d773c8ca6abc",
            "Resale flat prices based on registration date from Jan-2017 onwards",
            "csv", "registration"),
)

SUPPORTING_DATASETS: tuple[Dataset, ...] = (
    Dataset("resale_price_index", "d_14f63e595975691e7c24a27ae4c07c79",
            "HDB Resale Price Index (1Q2009 = 100), Quarterly", "csv"),
    Dataset("planning_area_boundary_2019", "d_4765db0e87b9c86336792efe8a1f7a66",
            "Master Plan 2019 Planning Area Boundary (No Sea)", "geojson"),
)

ALL_DATASETS: tuple[Dataset, ...] = RESALE_DATASETS + SUPPORTING_DATASETS


def get_dataset(key: str) -> Dataset:
    for ds in ALL_DATASETS:
        if ds.key == key:
            return ds
    raise KeyError(f"Unknown dataset key: {key}")
