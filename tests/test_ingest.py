"""Ingestion tests use a fake HTTP session, so they never touch the network."""

import pytest
import requests

from hdb import ingest
from hdb.config import get_dataset


class FakeResponse:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code = status
        self._payload = payload or {}
        self._content = content

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        yield self._content

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeSession:
    """Returns queued responses in order and records requested URLs."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []
        self.sent_headers = []
        self.headers = {}

    def get(self, url, timeout=None, stream=False, headers=None):
        self.sent_headers.append(headers)
        self.urls.append(url)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def make_client(responses):
    return ingest.DataGovClient(session=FakeSession(responses), min_interval=0,
                                backoff=0, sleep=lambda s: None)


CSV = b"quarter,index\n1990-Q1,24.3\n1990-Q2,24.4\n"
META = FakeResponse(payload={"code": 0, "data": {"lastUpdatedAt": "2026-10-27"}})
INITIATE = FakeResponse(payload={"code": 201, "data": {"message": "ok"}})
READY = FakeResponse(payload={"code": 0, "data": {"status": "DOWNLOAD_SUCCESS",
                                                 "url": "https://files/x.csv"}})
PENDING = FakeResponse(payload={"code": 0, "data": {"status": "DOWNLOAD_PENDING"}})


def test_download_csv_writes_file_and_manifest(tmp_path):
    ds = get_dataset("resale_price_index")
    client = make_client([META, INITIATE, PENDING, READY, FakeResponse(content=CSV)])
    manifest = {}
    assert ingest.download_dataset(ds, client, manifest, raw_dir=tmp_path)
    out = tmp_path / "resale_price_index.csv"
    assert out.read_bytes() == CSV
    entry = manifest["resale_price_index"]
    assert entry["records"] == 2
    assert entry["source_last_updated"] == "2026-10-27"
    assert entry["sha256"] == ingest.sha256_of(out)
    assert not list(tmp_path.glob("*.part"))


def test_retries_on_rate_limit_then_succeeds():
    client = make_client([FakeResponse(status=429), META])
    assert client.metadata("d_x")["lastUpdatedAt"] == "2026-10-27"


def test_retries_on_network_error_then_succeeds():
    client = make_client([requests.ConnectionError("down"), META])
    assert client.metadata("d_x")["lastUpdatedAt"] == "2026-10-27"


def test_gives_up_after_max_retries():
    client = make_client([FakeResponse(status=503)] * 5)
    with pytest.raises(ingest.IngestError, match="Giving up"):
        client.metadata("d_x")


def test_api_error_message_raises():
    client = make_client([FakeResponse(payload={"code": 1, "errorMsg": "bad id"})])
    with pytest.raises(ingest.IngestError, match="bad id"):
        client.metadata("d_x")


def test_existing_file_is_skipped(tmp_path):
    ds = get_dataset("resale_price_index")
    (tmp_path / "resale_price_index.csv").write_bytes(CSV)
    manifest = {"resale_price_index": {"downloaded_at": "x", "source_last_updated": "a"}}
    client = make_client([])  # any HTTP call would fail: no responses queued
    assert ingest.download_dataset(ds, client, manifest, raw_dir=tmp_path) is False


def test_check_updates_skips_when_unchanged(tmp_path):
    ds = get_dataset("resale_price_index")
    (tmp_path / "resale_price_index.csv").write_bytes(CSV)
    manifest = {"resale_price_index": {"source_last_updated": "2026-10-27"}}
    client = make_client([META])
    assert not ingest.download_dataset(ds, client, manifest, check_updates=True,
                                       raw_dir=tmp_path)


def test_empty_download_keeps_no_file(tmp_path):
    ds = get_dataset("resale_price_index")
    client = make_client([META, INITIATE, READY, FakeResponse(content=b"")])
    with pytest.raises(ingest.IngestError, match="empty"):
        ingest.download_dataset(ds, client, {}, raw_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_geojson_skips_initiate_and_accepts_url_without_status(tmp_path):
    ds = get_dataset("planning_area_boundary_2019")
    geo = b'{"type":"FeatureCollection","features":[{"type":"Feature"}]}'
    poll = FakeResponse(payload={"code": 0, "data": {"url": "https://files/x.geojson"}})
    session_client = make_client([META, poll, FakeResponse(content=geo)])
    manifest = {}
    ingest.download_dataset(ds, session_client, manifest, raw_dir=tmp_path)
    assert manifest["planning_area_boundary_2019"]["records"] == 1
    assert not any("initiate" in u for u in session_client.session.urls)


def test_download_all_reports_failures(tmp_path):
    ds = get_dataset("resale_price_index")
    client = make_client([FakeResponse(status=503)] * 5)
    with pytest.raises(ingest.IngestError, match="resale_price_index"):
        ingest.download_all([ds], client=client, manifest_path=tmp_path / "m.json",
                            raw_dir=tmp_path)


def test_api_key_sent_only_to_data_gov_sg(tmp_path):
    ds = get_dataset("resale_price_index")
    ready = FakeResponse(payload={"code": 0, "data": {
        "status": "DOWNLOAD_SUCCESS",
        "url": "https://s3.ap-southeast-1.amazonaws.com/bucket/x.csv?X-Amz-Signature=abc"}})
    session = FakeSession([META, INITIATE, ready, FakeResponse(content=CSV)])
    client = ingest.DataGovClient(session=session, min_interval=0, backoff=0,
                                  sleep=lambda s: None, api_key="test-key-123")
    ingest.download_dataset(ds, client, {}, raw_dir=tmp_path)
    for url, headers in zip(session.urls, session.sent_headers, strict=True):
        if "data.gov.sg" in url:
            assert headers == {"x-api-key": "test-key-123"}
        else:  # the temporary file link (another host) never receives the key
            assert headers is None


def test_api_key_read_from_environment(monkeypatch):
    monkeypatch.setenv(ingest.API_KEY_ENV, "env-key")
    session = FakeSession([META])
    client = ingest.DataGovClient(session=session, min_interval=0, sleep=lambda s: None)
    client.metadata("d_x")
    assert session.sent_headers == [{"x-api-key": "env-key"}]


def test_no_api_key_means_no_header(monkeypatch):
    monkeypatch.delenv(ingest.API_KEY_ENV, raising=False)
    session = FakeSession([META])
    ingest.DataGovClient(session=session, min_interval=0, sleep=lambda s: None).metadata("d_x")
    assert session.sent_headers == [None]


def test_errors_do_not_reveal_signed_link_or_key():
    url = "https://s3.example.com/f.csv?X-Amz-Signature=secret"
    client = make_client([FakeResponse(status=503)] * 5)
    with pytest.raises(ingest.IngestError) as err:
        client.request(url, rate_limited=False)
    assert "secret" not in str(err.value) and "s3.example.com/f.csv" in str(err.value)
