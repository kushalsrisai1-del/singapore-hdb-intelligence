"""Download source datasets from data.gov.sg into data/raw/.

How a download works (data.gov.sg dataset API):
1. CSV datasets: call `initiate-download`, then call `poll-download` until the file is ready.
   GeoJSON datasets: call `poll-download` directly.
2. `poll-download` returns a temporary link; the file is streamed from it to disk.

Reliability measures:
- A minimum gap between API calls, to stay under the public rate limits.
- Retries with increasing waits on rate limiting (HTTP 429), server errors and network errors.
- Files are written to a temporary ".part" file and renamed only when complete,
  so a failed download never leaves a half-written file that looks valid.
- A manifest (data/raw/manifest.json) records when each file was downloaded, the source's
  "last updated" date, row count and SHA-256 checksum, for reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from hdb import config
from hdb.config import Dataset

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}

# Optional free data.gov.sg API key (higher rate limits). Read from the environment, e.g. a
# GitHub Actions secret. Never stored in code or files, and only sent to data.gov.sg hosts.
API_KEY_ENV = "DATA_GOV_SG_API_KEY"
API_KEY_HOST_SUFFIX = ".data.gov.sg"


class IngestError(RuntimeError):
    """Raised when a dataset cannot be downloaded."""


def safe_url(url: str) -> str:
    """URL without its query string, for logs (download links carry temporary signatures)."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}"


class DataGovClient:
    """Small wrapper around the data.gov.sg API with rate limiting and retries."""

    def __init__(
        self,
        session: requests.Session | None = None,
        min_interval: float = 6.0,
        max_retries: int = 5,
        backoff: float = 10.0,
        timeout: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        api_key: str | None = None,
    ) -> None:
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", "singapore-hdb-intelligence/0.1")
        self._api_key = api_key or os.environ.get(API_KEY_ENV) or None
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.backoff = backoff
        self.timeout = timeout
        self._sleep = sleep
        self._last_call = 0.0

    def _wait_turn(self) -> None:
        gap = time.monotonic() - self._last_call
        if self._last_call and gap < self.min_interval:
            self._sleep(self.min_interval - gap)
        self._last_call = time.monotonic()

    def request(self, url: str, stream: bool = False, rate_limited: bool = True):
        """GET a URL, retrying on rate limits, server errors and network errors."""
        host = urlsplit(url).hostname or ""
        headers = ({"x-api-key": self._api_key}
                   if self._api_key and ("." + host).endswith(API_KEY_HOST_SUFFIX) else None)
        for attempt in range(1, self.max_retries + 1):
            if rate_limited:
                self._wait_turn()
            try:
                resp = self.session.get(url, timeout=self.timeout, stream=stream,
                                        headers=headers)
            except (requests.ConnectionError, requests.Timeout) as exc:
                reason = f"network error: {exc}"
            else:
                if resp.status_code not in RETRY_STATUS:
                    resp.raise_for_status()
                    return resp
                reason = f"HTTP {resp.status_code}"
                resp.close()
            if attempt == self.max_retries:
                raise IngestError(f"Giving up on {safe_url(url)} after {attempt} attempts "
                                  f"({reason})")
            wait = self.backoff * attempt
            log.warning("Attempt %d failed (%s). Retrying in %.0fs.", attempt, reason, wait)
            self._sleep(wait)
        raise IngestError(f"Unreachable: {url}")  # pragma: no cover

    def get_json(self, url: str) -> dict[str, Any]:
        payload = self.request(url).json()
        if payload.get("code") not in (0, 1, 201, None) or payload.get("errorMsg"):
            raise IngestError(f"API error from {url}: {payload.get('errorMsg') or payload}")
        return payload

    def metadata(self, dataset_id: str) -> dict[str, Any]:
        return self.get_json(config.API_METADATA_URL.format(id=dataset_id)).get("data", {})

    def download_url(self, ds: Dataset, max_polls: int = 20, poll_wait: float = 5.0) -> str:
        """Ask data.gov.sg to prepare the file and return a temporary download link."""
        if ds.file_format == "csv":
            self.get_json(config.API_INITIATE_URL.format(id=ds.dataset_id))
        for _ in range(max_polls):
            data = self.get_json(config.API_POLL_URL.format(id=ds.dataset_id)).get("data", {})
            status = data.get("status")
            # CSV responses carry a status; GeoJSON responses return only the link.
            if data.get("url") and status in (None, "DOWNLOAD_SUCCESS"):
                return data["url"]
            if status and "FAIL" in str(status).upper():
                raise IngestError(f"{ds.key}: data.gov.sg reported status {status}")
            log.info("%s: file not ready yet (status=%s). Waiting.", ds.key, status)
            self._sleep(poll_wait)
        raise IngestError(f"{ds.key}: file was not ready after {max_polls} polls")


# ---------------------------------------------------------------- manifest helpers

def load_manifest(path: Path = config.MANIFEST_PATH) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_manifest(manifest: dict[str, Any], path: Path = config.MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_records(path: Path, file_format: str) -> int:
    if file_format == "csv":
        with path.open("rb") as f:
            return max(sum(1 for _ in f) - 1, 0)  # minus header
    if file_format == "geojson":
        return len(json.loads(path.read_text(encoding="utf-8")).get("features", []))
    raise ValueError(f"Unsupported format: {file_format}")


def _stream_to_file(client: DataGovClient, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        # The temporary link is not a rate-limited API endpoint.
        with client.request(url, stream=True, rate_limited=False) as resp, part.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        if part.stat().st_size == 0:
            raise IngestError(f"Downloaded file is empty: {dest.name}")
        os.replace(part, dest)
    finally:
        if part.exists():
            part.unlink()


# ---------------------------------------------------------------- public API

def download_dataset(
    ds: Dataset,
    client: DataGovClient,
    manifest: dict[str, Any],
    force: bool = False,
    check_updates: bool = False,
    raw_dir: Path | None = None,
) -> bool:
    """Download one dataset. Returns True if a new file was downloaded.

    By default an existing file is kept (offline, reproducible re-runs).
    `check_updates=True` re-downloads when the source's "last updated" date has changed.
    `force=True` always re-downloads.
    """
    dest = (raw_dir / dest_name(ds)) if raw_dir else ds.raw_path
    entry = manifest.get(ds.key)
    meta: dict[str, Any] | None = None

    if dest.exists() and entry and not force:
        if not check_updates:
            log.info("%s: already downloaded (%s). Skipping.", ds.key, entry.get("downloaded_at"))
            return False
        meta = client.metadata(ds.dataset_id)
        if meta.get("lastUpdatedAt") == entry.get("source_last_updated"):
            log.info("%s: up to date. Skipping.", ds.key)
            return False
        log.info("%s: source updated (%s). Re-downloading.", ds.key, meta.get("lastUpdatedAt"))

    meta = meta or client.metadata(ds.dataset_id)
    log.info("%s: downloading '%s'", ds.key, ds.title)
    url = client.download_url(ds)
    _stream_to_file(client, url, dest)

    records = count_records(dest, ds.file_format)
    if records == 0:
        raise IngestError(f"{ds.key}: downloaded file has no records")
    manifest[ds.key] = {
        "dataset_id": ds.dataset_id,
        "title": ds.title,
        "source_url": ds.source_url,
        "file": dest.name,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_last_updated": meta.get("lastUpdatedAt"),
        "source_coverage_start": meta.get("coverageStart"),
        "source_coverage_end": meta.get("coverageEnd"),
        "records": records,
        "bytes": dest.stat().st_size,
        "sha256": sha256_of(dest),
        "licence": config.LICENCE_NAME,
    }
    log.info("%s: saved %s (%d records)", ds.key, dest.name, records)
    return True


def dest_name(ds: Dataset) -> str:
    return ds.raw_path.name


def download_all(
    datasets: Iterable[Dataset] = config.ALL_DATASETS,
    force: bool = False,
    check_updates: bool = False,
    client: DataGovClient | None = None,
    manifest_path: Path = config.MANIFEST_PATH,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Download every dataset, saving the manifest after each one."""
    client = client or DataGovClient()
    manifest = load_manifest(manifest_path)
    failures: list[str] = []
    for ds in datasets:
        try:
            if download_dataset(ds, client, manifest, force, check_updates, raw_dir):
                save_manifest(manifest, manifest_path)
        except (IngestError, requests.RequestException, ValueError) as exc:
            log.error("%s: download failed: %s", ds.key, exc)
            failures.append(ds.key)
    if failures:
        raise IngestError(f"Failed to download: {', '.join(failures)}")
    return manifest
