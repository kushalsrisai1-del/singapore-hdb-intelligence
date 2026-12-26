"""Safe automated data update (run by GitHub Actions; also works locally).

Usage:
    python -m hdb.update            # update only if a source dataset changed
    python -m hdb.update --force    # rebuild even if nothing changed

What it does:
1. Asks data.gov.sg (metadata only, cheap) whether any dataset's "last updated" date differs
   from the committed manifest (reports/data_manifest.json). If not: logs "no_change", stops.
2. Downloads ALL datasets into a separate staging folder and rebuilds the processed data
   there, with the normal cleaning and validation. The live files are not touched.
3. Runs safety checks comparing the new data with the current data (no large row losses,
   no going back in time, no jump in duplicate records, historical years stable).
4. Only if everything passes AND the data really changed, replaces the live files all or
   nothing (new copies first, then swap; any error restores the previous files).
   Unchanged files are left byte-for-byte as they are.
5. Records the run: every run in logs/data_update_runs.json (not committed; uploaded as a
   GitHub Actions artifact), and successful data updates only in the committed
   reports/data_updates.json.

It never retrains or replaces the model. A failed update leaves the existing data in place,
is never written to the committed log, and exits with code 1 so the GitHub Actions run is
marked as failed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from hdb import config, eda, ingest, pipeline, summaries
from hdb.logging_utils import setup_logging

log = logging.getLogger("hdb.update")

STAGING_DIR = config.INTERIM_DIR / "update_staging"
RUN_LOG_PATH = config.LOGS_DIR / "data_update_runs.json"  # every run; never committed
STATUS_PATH = config.LOGS_DIR / "update_status.txt"       # last status, read by the workflow
LOG_KEEP = 200

# Safety thresholds (a real HDB update adds rows; it should never remove many)
MAX_ROW_DROP_PCT = 0.5            # total rows may fall by at most 0.5% (small revisions)
MAX_HISTORY_CHANGE_PCT = 0.5      # rows before RESALE_SPLIT_YEAR are effectively fixed
MAX_DUPLICATE_SHARE_RISE_PP = 0.1  # share of exact duplicates may rise by 0.1 points at most

PUBLISHED_FILES = [config.RESALE_HISTORY_FILE, config.RESALE_RECENT_FILE,
                   pipeline.RPI_OUT, pipeline.PLANNING_AREAS_OUT, *summaries.FILES.values()]
PUBLISHED_REPORTS = [pipeline.QUALITY_REPORT, config.DATA_MANIFEST_PATH.name]


class UpdateRejected(RuntimeError):
    """The new data failed a safety check; the existing data was kept."""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- steps

def changed_datasets(metadata_fn: Callable[[str], dict], manifest: dict) -> list[str]:
    """Datasets whose source 'last updated' date differs from the committed manifest."""
    changed = []
    for ds in config.ALL_DATASETS:
        remote = metadata_fn(ds.dataset_id).get("lastUpdatedAt")
        local = manifest.get(ds.key, {}).get("source_last_updated")
        if remote is None:
            raise ingest.IngestError(f"{ds.key}: no 'lastUpdatedAt' in source metadata")
        if remote != local:
            log.info("%s: source updated (%s -> %s)", ds.key, local, remote)
            changed.append(ds.key)
    return changed


def safety_checks(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    """Reasons to reject the new data. Empty list = safe to publish."""
    problems = []
    if list(old.columns) != list(new.columns):
        problems.append("columns changed")
    if len(new) < len(old) * (1 - MAX_ROW_DROP_PCT / 100):
        problems.append(f"row count fell from {len(old):,} to {len(new):,}")
    if new["month"].max() < old["month"].max():
        problems.append(f"latest month went back from {old['month'].max():%Y-%m} to "
                        f"{new['month'].max():%Y-%m}")
    old_hist = int((old["year"] < config.RESALE_SPLIT_YEAR).sum())
    new_hist = int((new["year"] < config.RESALE_SPLIT_YEAR).sum())
    if old_hist and abs(new_hist - old_hist) / old_hist * 100 > MAX_HISTORY_CHANGE_PCT:
        problems.append(f"historical rows changed from {old_hist:,} to {new_hist:,}")
    rise = (new["is_exact_duplicate"].mean() - old["is_exact_duplicate"].mean()) * 100
    if rise > MAX_DUPLICATE_SHARE_RISE_PP:
        problems.append(f"share of duplicate records rose by {rise:.2f} percentage points")
    return problems


ROW_IDENTITY = ["month", "town", "flat_type", "block", "street_name", "storey_range",
                "floor_area_sqm", "flat_model", "lease_commence_year", "remaining_lease_years",
                "resale_price"]
MAX_REMOVED_ROWS_PCT = 0.1  # official revisions remove a handful of rows, never many


def row_changes(old: pd.DataFrame, new: pd.DataFrame) -> dict[str, Any]:
    """Exact rows added and removed (duplicates counted), so source revisions are visible."""
    def counts(df):
        h = pd.util.hash_pandas_object(df[ROW_IDENTITY].astype(str), index=False)
        return h.value_counts(), h

    oc, oh = counts(old)
    nc, nh = counts(new)
    removed = (oc - nc.reindex(oc.index).fillna(0)).clip(lower=0)
    added = (nc - oc.reindex(nc.index).fillna(0)).clip(lower=0)
    removed = removed[removed > 0]
    added = added[added > 0]

    def by_month(df, hashes, which):
        rows = df[hashes.isin(which.index).to_numpy()]
        return {f"{m:%Y-%m}": int(c) for m, c in rows.groupby("month").size().items()}

    return {"rows_added": int(added.sum()), "rows_removed": int(removed.sum()),
            "added_by_month": by_month(new, nh, added),
            "removed_by_month": by_month(old, oh, removed)}


def _same_file(a: Path, b: Path) -> bool:
    return a.exists() and b.exists() and ingest.sha256_of(a) == ingest.sha256_of(b)


def publish(staging_processed: Path, staging_reports: Path, processed_dir: Path,
            reports_dir: Path) -> list[str]:
    """Replace the live files with the new ones, all or nothing. Returns changed file names.

    If the data itself is unchanged, nothing at all is touched (no commit). Otherwise:
    1. copy every new file next to its target as '.part' (live files untouched so far),
    2. move each live file aside as '.bak' and put the new file in place,
    3. if anything fails, put every '.bak' back, so the previous valid dataset remains.
    """
    pairs = [(staging_processed / n, processed_dir / n) for n in PUBLISHED_FILES]
    pairs += [(staging_reports / n, reports_dir / n) for n in PUBLISHED_REPORTS]
    for src, _dst in pairs:
        if not src.exists():
            raise UpdateRejected(f"expected output missing: {src.name}")
    if all(_same_file(staging_processed / n, processed_dir / n) for n in PUBLISHED_FILES):
        return []
    pairs = [(s, d) for s, d in pairs if not _same_file(s, d)]

    parts = []
    try:
        for src, dst in pairs:  # step 1
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + ".part")
            shutil.copyfile(src, part)
            parts.append(part)
    except Exception:
        for part in parts:
            part.unlink(missing_ok=True)
        raise

    replaced: list[tuple[Path, Path | None]] = []
    try:
        for (_src, dst), part in zip(pairs, parts, strict=True):  # step 2
            bak = dst.with_name(dst.name + ".bak") if dst.exists() else None
            if bak is not None:
                os.replace(dst, bak)
            replaced.append((dst, bak))
            os.replace(part, dst)
    except Exception:
        for dst, bak in reversed(replaced):  # step 3: roll back
            if bak is not None and bak.exists():
                os.replace(bak, dst)
            elif bak is None:
                dst.unlink(missing_ok=True)
        for part in parts:
            part.unlink(missing_ok=True)
        raise
    for _dst, bak in replaced:
        if bak is not None:
            bak.unlink(missing_ok=True)
    return [dst.name for _src, dst in pairs]


def append_log(entry: dict, path: Path) -> None:
    data = json.loads(path.read_text("utf-8")) if path.exists() else {"entries": []}
    data["entries"] = (data.get("entries", []) + [entry])[-LOG_KEEP:]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _default_download(raw_dir: Path) -> None:
    ingest.download_all(force=True, raw_dir=raw_dir, manifest_path=raw_dir / "manifest.json")


def run_update(
    force: bool = False,
    metadata_fn: Callable[[str], dict] | None = None,
    download_fn: Callable[[Path], None] | None = None,
    processed_dir: Path = config.PROCESSED_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    staging_dir: Path = STAGING_DIR,
    run_log_path: Path = RUN_LOG_PATH,
) -> dict[str, Any]:
    """Run one update. Never raises (errors become status 'failed').

    Every run (updated, no_change, failed) is recorded in the run log (`logs/`, not
    committed; uploaded as a GitHub Actions artifact). Only successful data updates are also
    recorded in the committed log reports/data_updates.json, together with the new data.
    """
    entry: dict[str, Any] = {"started_at": now(), "status": "running", "forced": force,
                             "source": "data.gov.sg (HDB resale, HDB RPI, URA boundaries)"}
    manifest_path = reports_dir / config.DATA_MANIFEST_PATH.name
    try:
        if metadata_fn is None:
            client = ingest.DataGovClient()
            metadata_fn = client.metadata
        manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() \
            else {}
        changed = changed_datasets(metadata_fn, manifest)
        entry["changed_datasets"] = changed
        current = eda.load_resale(processed_dir) if (
            processed_dir / config.RESALE_RECENT_FILE).exists() else None
        if current is not None:
            entry["rows_before"] = int(len(current))
        if not changed and not force:
            entry["status"] = "no_change"
            if current is not None:
                entry["last_month"] = f"{current['month'].max():%Y-%m}"
            return entry

        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raw, proc, rep = staging_dir / "raw", staging_dir / "processed", staging_dir / "reports"
        raw.mkdir(parents=True)
        (download_fn or _default_download)(raw)
        pipeline.process(raw, proc, rep)  # cleaning + validation (raises on bad data)
        new = eda.load_resale(proc)
        if current is not None:
            problems = safety_checks(current, new)
            changes = row_changes(current, new)
            entry.update(changes)
            if changes["rows_removed"] > len(current) * MAX_REMOVED_ROWS_PCT / 100:
                problems.append(f"{changes['rows_removed']:,} existing rows would be removed "
                                f"(limit {MAX_REMOVED_ROWS_PCT}%)")
            if problems:
                raise UpdateRejected("; ".join(problems))
        entry["files_changed"] = publish(proc, rep, processed_dir, reports_dir)
        entry["rows_after"] = int(len(new))
        entry["last_month"] = f"{new['month'].max():%Y-%m}"
        entry["status"] = "updated" if entry["files_changed"] else "no_change"
        shutil.rmtree(staging_dir, ignore_errors=True)
    except Exception as exc:  # any failure: keep the existing data, report clearly
        entry["status"] = "failed"
        entry["error"] = f"{type(exc).__name__}: {exc}"
        log.error("Update failed, existing data kept: %s", entry["error"])
        log.debug("".join(traceback.format_exception(exc)))
    finally:
        entry["finished_at"] = now()
        append_log(entry, run_log_path)
    if entry["status"] == "updated":  # committed log: successful data updates only
        entry["finished_at"] = now()
        append_log(entry, reports_dir / config.UPDATE_LOG_PATH.name)
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check for and apply HDB data updates")
    parser.add_argument("--force", action="store_true", help="rebuild even if unchanged")
    args = parser.parse_args(argv)
    setup_logging()
    entry = run_update(force=args.force)
    log.info("Update result: %s", {k: entry.get(k) for k in
                                   ("status", "changed_datasets", "files_changed",
                                    "rows_before", "rows_after", "last_month", "error")})
    report_to_github(entry)
    return 1 if entry["status"] == "failed" else 0


def report_to_github(entry: dict, status_path: Path | None = None) -> None:
    """Write the final status to a file (read by the workflow after any retry) and, in
    GitHub Actions, add a short run summary."""
    status_path = status_path or STATUS_PATH
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(entry["status"], encoding="utf-8")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        lines = [f"## HDB data update: **{entry['status']}**", ""]
        lines += [f"- {k}: {entry[k]}" for k in
                  ("changed_datasets", "rows_before", "rows_after", "last_month",
                   "files_changed", "error") if k in entry]
        with open(summary, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
