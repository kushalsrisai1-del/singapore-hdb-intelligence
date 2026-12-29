"""Tests for the automated data update: no network, temporary folders only."""

import json

import pandas as pd
import pytest

from hdb import config, eda, summaries, update
from tests.test_pipeline import write_raw_files

ALL_KEYS = [d.key for d in config.ALL_DATASETS]


def metadata_returning(dates: dict):
    by_id = {d.dataset_id: d.key for d in config.ALL_DATASETS}
    return lambda dataset_id: {"lastUpdatedAt": dates[by_id[dataset_id]]}


def good_download(raw_dir, dates=None, extra_sale=False):
    """Fake download: fixture files plus a manifest recording each source's date."""
    write_raw_files(raw_dir)
    if extra_sale:  # one genuinely new 2026 sale in the 2017-onwards file
        p = raw_dir / "resale_2017_onwards.csv"
        df = pd.read_csv(p, dtype=str)
        pd.concat([df, df.iloc[[0]].assign(month="2026-11", resale_price="700000")]).to_csv(
            p, index=False)
    dates = dates or {}
    manifest = {k: {"dataset_id": config.get_dataset(k).dataset_id,
                    "source_last_updated": dates.get(k, "2027-01-05"), "sha256": "x"}
                for k in ALL_KEYS}
    (raw_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def failing_download(raw_dir):
    raise update.ingest.IngestError("data.gov.sg returned HTTP 503 five times")


@pytest.fixture
def env(tmp_path):
    """A 'live' project state built from the small fixture data, plus run-log location."""
    processed, reports = tmp_path / "processed", tmp_path / "reports"
    raw = tmp_path / "raw0"
    raw.mkdir()
    good_download(raw)
    update.pipeline.process(raw, processed, reports)
    return {"processed_dir": processed, "reports_dir": reports,
            "staging_dir": tmp_path / "staging", "run_log_path": tmp_path / "logs" / "runs.json"}


def snapshot(env):
    """Bytes of every committed file the update could touch."""
    files = list(env["processed_dir"].iterdir()) + list(env["reports_dir"].iterdir())
    return {p.name: p.read_bytes() for p in files if p.is_file()}


def committed_log(env):
    p = env["reports_dir"] / "data_updates.json"
    return json.loads(p.read_text("utf-8"))["entries"] if p.exists() else []


def run_log(env):
    return json.loads(env["run_log_path"].read_text("utf-8"))["entries"]


NEW = {k: "2027-02-01" for k in ALL_KEYS}


# ---------------------------------------------------------------- outcomes

def test_no_change_touches_nothing(env):
    before = snapshot(env)
    entry = update.run_update(metadata_fn=metadata_returning({k: "2027-01-05" for k in ALL_KEYS}),
                              download_fn=pytest.fail, **env)
    assert entry["status"] == "no_change" and entry["changed_datasets"] == []
    assert snapshot(env) == before          # no committed file changes -> no commit
    assert committed_log(env) == []         # not a data update
    assert run_log(env)[-1]["status"] == "no_change"


def test_source_date_changed_but_data_identical_touches_nothing(env):
    before = snapshot(env)
    entry = update.run_update(metadata_fn=metadata_returning(NEW),
                              download_fn=lambda raw: good_download(raw, NEW), **env)
    assert entry["status"] == "no_change" and entry["files_changed"] == []
    assert entry["changed_datasets"] == ALL_KEYS
    assert snapshot(env) == before and committed_log(env) == []
    assert not env["staging_dir"].exists()


def test_genuinely_new_sales_are_published_and_logged(env):
    before = eda.load_resale(env["processed_dir"])
    history = (env["processed_dir"] / config.RESALE_HISTORY_FILE).read_bytes()
    entry = update.run_update(force=True, metadata_fn=metadata_returning(NEW),
                              download_fn=lambda raw: good_download(raw, NEW, extra_sale=True),
                              **env)
    assert entry["status"] == "updated"
    assert entry["rows_after"] == len(before) + 1
    assert set(entry["files_changed"]) == {config.RESALE_RECENT_FILE, "data_quality.json",
                                           "data_manifest.json", *summaries.FILES.values()
                                           } - {summaries.FILES[summaries.MILLION],
                                                summaries.FILES[summaries.FORM]}
    # (the new sale is below $1,000,000 and later than the years the estimator learned from,
    # so the million-dollar file and the choices in its form are rightly unchanged)
    tables = {name: summaries.load(name, env["processed_dir"]) for name in summaries.FILES}
    summaries.check(tables, eda.load_resale(env["processed_dir"]))  # they match the new sales
    assert (env["processed_dir"] / config.RESALE_HISTORY_FILE).read_bytes() == history
    assert [e["status"] for e in committed_log(env)] == ["updated"]
    assert not list(env["processed_dir"].glob("*.bak")) and not list(
        env["processed_dir"].glob("*.part"))


# ---------------------------------------------------------------- failures

def assert_failed_safely(env, entry, before, text):
    assert entry["status"] == "failed" and text in entry["error"]
    assert snapshot(env) == before          # previous valid data and reports untouched
    assert committed_log(env) == []         # a failure is never recorded as an update
    assert run_log(env)[-1]["status"] == "failed"


def test_failed_download_keeps_existing_data(env):
    before = snapshot(env)
    entry = update.run_update(force=True, metadata_fn=metadata_returning(NEW),
                              download_fn=failing_download, **env)
    assert_failed_safely(env, entry, before, "HTTP 503")


def test_invalid_new_data_is_rejected(env):
    before = snapshot(env)

    def bad_download(raw_dir):
        good_download(raw_dir, NEW)
        p = raw_dir / "resale_2017_onwards.csv"
        df = pd.read_csv(p, dtype=str)
        df.loc[0, "resale_price"] = "-5"  # impossible price -> validation error
        df.to_csv(p, index=False)

    entry = update.run_update(force=True, metadata_fn=metadata_returning(NEW),
                              download_fn=bad_download, **env)
    assert_failed_safely(env, entry, before, "resale_price")


def test_summary_that_does_not_match_is_rejected(env, monkeypatch):
    before = snapshot(env)
    real = summaries.build_monthly
    monkeypatch.setattr(summaries, "build_monthly",
                        lambda df: real(df).assign(sales=lambda t: t["sales"] + 1))
    entry = update.run_update(force=True, metadata_fn=metadata_returning(NEW),
                              download_fn=lambda raw: good_download(raw, NEW, extra_sale=True),
                              **env)
    assert_failed_safely(env, entry, before, "Summary files do not match")


def test_metadata_failure_is_reported(env):
    before = snapshot(env)

    def broken(_):
        raise update.ingest.IngestError("network down")

    entry = update.run_update(metadata_fn=broken, **env)
    assert_failed_safely(env, entry, before, "network down")


def test_failure_while_replacing_files_rolls_back(env, monkeypatch):
    """Even a crash in the middle of swapping files leaves the previous dataset intact."""
    before = snapshot(env)
    real_replace = update.os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        if env["processed_dir"] not in update.Path(dst).parents:
            return real_replace(src, dst)  # building in staging: only the swap should fail
        calls["n"] += 1
        if calls["n"] == 4:  # fail after some files were already swapped in
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(update.os, "replace", flaky_replace)
    entry = update.run_update(force=True, metadata_fn=metadata_returning(NEW),
                              download_fn=lambda raw: good_download(raw, NEW, extra_sale=True),
                              **env)
    monkeypatch.setattr(update.os, "replace", real_replace)
    assert calls["n"] > 4  # the swap really was interrupted, then rolled back
    assert_failed_safely(env, entry, before, "disk full")
    assert not list(env["processed_dir"].glob("*.bak")) and not list(
        env["processed_dir"].glob("*.part"))


def test_status_file_and_github_summary(tmp_path, monkeypatch):
    status, summary = tmp_path / "status.txt", tmp_path / "gh_summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    update.report_to_github({"status": "failed", "error": "IngestError: x"}, status)
    update.report_to_github({"status": "updated"}, status)  # a retry overwrites the status
    assert status.read_text("utf-8") == "updated"
    assert "**failed**" in summary.read_text("utf-8") and "**updated**" in summary.read_text(
        "utf-8")


# ---------------------------------------------------------------- safety checks

@pytest.fixture
def frame(env):
    return eda.load_resale(env["processed_dir"])


def test_safety_checks_pass_for_same_data(frame):
    assert update.safety_checks(frame, frame.copy()) == []


def test_safety_checks_catch_lost_rows_and_history_changes(frame):
    problems = update.safety_checks(frame, frame.iloc[2:])
    assert any("row count fell" in p for p in problems)
    assert any("historical rows" in p for p in problems)


def test_safety_checks_catch_time_going_backwards(frame):
    newer = frame.copy()
    newer.loc[newer["month"].idxmax(), "month"] = pd.Timestamp("2010-01-01")
    assert any("latest month went back" in p for p in update.safety_checks(frame, newer))


def test_safety_checks_catch_duplicates(frame):
    dup = pd.concat([frame, frame], ignore_index=True)
    dup["is_exact_duplicate"] = [False] * len(frame) + [True] * len(frame)
    assert any("duplicate" in p for p in update.safety_checks(frame, dup))


def test_log_keeps_last_entries(tmp_path):
    path = tmp_path / "log.json"
    for i in range(update.LOG_KEEP + 5):
        update.append_log({"n": i}, path)
    entries = json.loads(path.read_text("utf-8"))["entries"]
    assert len(entries) == update.LOG_KEEP and entries[-1]["n"] == update.LOG_KEEP + 4


def test_row_changes_counts_additions_and_revisions(frame):
    revised = frame.copy()
    revised.loc[revised.index[-1], "resale_price"] = 1.0  # one sale corrected by the source
    extra = frame.iloc[[0]].assign(month=pd.Timestamp("2026-12-01"))
    revised = pd.concat([revised, extra], ignore_index=True)
    ch = update.row_changes(frame, revised)
    assert ch["rows_added"] == 2 and ch["rows_removed"] == 1
    assert ch["added_by_month"]["2026-12"] >= 1
    assert sum(ch["removed_by_month"].values()) == 1


def test_update_records_added_and_removed_rows(env):
    entry = update.run_update(force=True, metadata_fn=metadata_returning(NEW),
                              download_fn=lambda raw: good_download(raw, NEW, extra_sale=True),
                              **env)
    assert entry["rows_added"] == 1 and entry["rows_removed"] == 0
    assert committed_log(env)[-1]["rows_added"] == 1


def test_mass_removal_is_rejected(env):
    before = snapshot(env)

    def shrunk(raw_dir):
        good_download(raw_dir, NEW)
        p = raw_dir / "resale_1990_1999.csv"
        df = pd.read_csv(p, dtype=str)
        df.assign(resale_price="51000").to_csv(p, index=False)  # every 1990s row rewritten

    entry = update.run_update(force=True, metadata_fn=metadata_returning(NEW),
                              download_fn=shrunk, **env)
    assert_failed_safely(env, entry, before, "existing rows would be removed")
