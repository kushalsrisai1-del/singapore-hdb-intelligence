"""End-to-end test of the processing step on tiny raw files (no network)."""

import json
from datetime import date

import pandas as pd

from hdb import config, eda, pipeline, summaries
from tests.conftest import make_raw


def write_raw_files(raw_dir):
    rows_by_key = {
        "resale_1990_1999": (make_raw([["1990-01", "ANG MO KIO", "3 ROOM", "1", "AMK AVE 1",
                                        "01 TO 03", "67", "NEW GENERATION", "1980", "50000"]]),),
        "resale_2000_2012feb": (make_raw([["2005-05", "BEDOK", "4 ROOM", "2", "BEDOK NTH",
                                           "04 TO 06", "90", "Model A", "1990", "250000"]]),),
        "resale_2012mar_2014": (make_raw([["2013-01", "BISHAN", "5 ROOM", "3", "BISHAN ST 1",
                                           "06 TO 10", "120", "Improved", "1988", "600000"]]),),
        "resale_2015_2016": (make_raw([["2015-01", "CLEMENTI", "3 ROOM", "4", "CLEMENTI AVE 1",
                                        "07 TO 09", "68", "Improved", "1980", "64",
                                        "300000"]], with_lease=True),),
        "resale_2017_onwards": (make_raw([["2026-12", "PUNGGOL", "4 ROOM", "5", "PUNGGOL DR",
                                           "13 TO 15", "93", "Model A", "2018",
                                           "90 years 01 month", "650000"]], with_lease=True),),
    }
    for key, (df,) in rows_by_key.items():
        df.to_csv(raw_dir / f"{key}.csv", index=False)
    pd.DataFrame({"quarter": ["2026-Q2", "2026-Q3"], "index": ["202.8", "202.5"]}).to_csv(
        raw_dir / "resale_price_index.csv", index=False)
    (raw_dir / "planning_area_boundary_2019.geojson").write_text(
        '{"type":"FeatureCollection","features":[]}', encoding="utf-8")


def test_process_end_to_end(tmp_path):
    raw, processed, reports = tmp_path / "raw", tmp_path / "processed", tmp_path / "reports"
    raw.mkdir()
    write_raw_files(raw)

    report = pipeline.process(raw, processed, reports, today=date(2026, 12, 15))

    df = eda.load_resale(processed)
    assert len(df) == 5
    assert set(df["source_dataset"]) == {d.key for d in config.RESALE_DATASETS}
    assert df["remaining_lease_source"].value_counts().to_dict() == {
        "estimated": 3, "official": 2}
    assert report["coverage"]["partial_months"] == ["2026-12"]
    assert (processed / pipeline.RPI_OUT).exists()
    assert (processed / pipeline.PLANNING_AREAS_OUT).exists()
    tables = {name: summaries.load(name, processed) for name in summaries.FILES}
    summaries.check(tables, df)  # built in the same run, and they match the sales
    saved = json.loads((reports / pipeline.QUALITY_REPORT).read_text(encoding="utf-8"))
    assert saved["rows"] == 5


def test_main_returns_error_code_when_raw_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "process",
                        lambda: pipeline.read_raw_csv(tmp_path / "missing.csv"))
    assert pipeline.main(["--skip-download"]) == 1
