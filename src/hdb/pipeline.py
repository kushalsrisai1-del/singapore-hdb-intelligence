"""Run the full data pipeline: download -> clean -> validate -> save.

Usage (from the project root, with the virtual environment active):
    python -m hdb.pipeline                  # download missing files, then process
    python -m hdb.pipeline --skip-download  # process existing raw files only (offline)
    python -m hdb.pipeline --check-updates  # re-download datasets that changed at source
    python -m hdb.pipeline --force-download # re-download everything

Outputs:
    data/processed/resale_history.parquet  cleaned sales before 2017 (static)
    data/processed/resale_recent.parquet   cleaned sales from 2017 (rewritten by updates)
    data/processed/resale_price_index.parquet
    data/processed/planning_areas.geojson  URA 2019 planning area boundaries
    data/processed/summary_*.parquet       small tables for the light pages (hdb.summaries)
    reports/data_quality.json              validation and coverage report
    reports/data_manifest.json             source versions and checksums (committed)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from hdb import config, ingest, summaries
from hdb.clean import clean_price_index, clean_resale, combine, partial_month_start
from hdb.logging_utils import setup_logging
from hdb.validate import ValidationError, validate_resale

log = logging.getLogger("hdb.pipeline")

RPI_OUT = "resale_price_index.parquet"
PLANNING_AREAS_OUT = "planning_areas.geojson"
QUALITY_REPORT = "data_quality.json"


def read_raw_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Raw file not found: {path}. Run `python -m hdb.pipeline` without --skip-download."
        )
    # Read everything as text; types are converted explicitly during cleaning.
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write to a temporary file first, then rename, so outputs are never half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def process(
    raw_dir: Path = config.RAW_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    today: date | None = None,
) -> dict[str, Any]:
    """Clean, validate and save all datasets from existing raw files."""
    partial_from = partial_month_start(today)
    frames = []
    for ds in config.RESALE_DATASETS:
        raw = read_raw_csv(raw_dir / ds.raw_path.name)
        log.info("%s: read %d rows", ds.key, len(raw))
        frames.append(clean_resale(raw, ds, partial_from))
    resale = combine(frames)
    log.info("Combined resale table: %d rows", len(resale))

    report = validate_resale(resale, today=pd.Timestamp(today) if today else None)
    tables = summaries.build_all(resale)  # checked against the sales; raises before any write

    rpi_ds = config.get_dataset("resale_price_index")
    rpi = clean_price_index(read_raw_csv(raw_dir / rpi_ds.raw_path.name))
    report["resale_price_index"] = {
        "rows": int(len(rpi)),
        "first_quarter": f"{rpi['year'].iloc[0]}-Q{rpi['quarter'].iloc[0]}",
        "last_quarter": f"{rpi['year'].iloc[-1]}-Q{rpi['quarter'].iloc[-1]}",
    }

    split = resale["year"] < config.RESALE_SPLIT_YEAR
    _write_parquet(resale[split], processed_dir / config.RESALE_HISTORY_FILE)
    _write_parquet(resale[~split], processed_dir / config.RESALE_RECENT_FILE)
    _write_parquet(rpi, processed_dir / RPI_OUT)
    summaries.write(tables, processed_dir)
    geo_src = raw_dir / config.get_dataset("planning_area_boundary_2019").raw_path.name
    if geo_src.exists():
        shutil.copyfile(geo_src, processed_dir / PLANNING_AREAS_OUT)
    else:
        log.warning("Planning area boundaries not found at %s; skipped", geo_src)

    manifest = ingest.load_manifest(raw_dir / config.MANIFEST_PATH.name)
    report["built_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    report["partial_month_rule"] = (
        f"Months on or after {partial_from:%Y-%m} (the build month) are flagged as partial, "
        "because HDB is still registering transactions for them."
    )
    report["sources"] = {
        k: {f: v.get(f) for f in ("dataset_id", "title", "source_url", "downloaded_at",
                                  "source_last_updated", "records", "sha256")}
        for k, v in manifest.items()
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / config.DATA_MANIFEST_PATH.name).write_text(
        json.dumps(report["sources"], indent=2, sort_keys=True), encoding="utf-8")
    (reports_dir / QUALITY_REPORT).write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    log.info("Saved processed data to %s and report to %s", processed_dir,
             reports_dir / QUALITY_REPORT)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Singapore HDB Intelligence data pipeline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--skip-download", action="store_true",
                       help="use existing raw files only")
    group.add_argument("--check-updates", action="store_true",
                       help="re-download datasets updated at source")
    group.add_argument("--force-download", action="store_true",
                       help="re-download all datasets")
    args = parser.parse_args(argv)

    setup_logging()
    try:
        if not args.skip_download:
            ingest.download_all(force=args.force_download, check_updates=args.check_updates)
        process()
    except (ingest.IngestError, ValidationError, FileNotFoundError, ValueError) as exc:
        log.error("Pipeline failed: %s", exc)
        return 1
    log.info("Pipeline finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
