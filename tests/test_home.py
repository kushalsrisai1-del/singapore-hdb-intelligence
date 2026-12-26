"""Home page: every card links to a page, and the data date says what it really is."""

import json
import re
import shutil

import pytest

from hdb import config

APP_DIR = config.PROJECT_ROOT / "app"


def _home():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    return at


def test_every_main_page_has_a_clickable_card():
    links = [e.proto.label for e in _home().get("page_link")]
    for title in ("Price estimator", "Affordability", "Market dashboard", "Lease decay",
                  "Million-dollar flats", "Interactive Explorer", "Model evaluation",
                  "Model explanations"):
        assert links.count(f"**{title}**") == 1, title


@pytest.mark.parametrize("log, expected", [
    (None, "Data built on 2026-12-16"),
    ([{"status": "updated", "finished_at": "2027-01-02T03:20:00+00:00"}],
     "Sources last checked 2027-01-02"),
    ([{"status": "failed", "finished_at": "2027-01-02T03:20:00+00:00"}],
     "Data built on 2026-12-16"),
])
def test_date_label_only_claims_a_check_when_one_is_recorded(tmp_path, monkeypatch, log,
                                                             expected):
    reports = tmp_path / "reports"
    reports.mkdir()
    shutil.copy(config.REPORTS_DIR / "data_quality.json", reports)
    quality = json.loads((reports / "data_quality.json").read_text("utf-8"))
    quality["built_at"] = "2026-12-16T06:44:37+00:00"
    (reports / "data_quality.json").write_text(json.dumps(quality), "utf-8")
    if log is not None:
        (reports / "data_updates.json").write_text(json.dumps({"entries": log}), "utf-8")
    monkeypatch.setattr(config, "REPORTS_DIR", reports)
    assert any(expected in m.value for m in _home().markdown)


def test_every_page_sets_its_own_browser_tab_title():
    titles = {}
    for f in APP_DIR.glob("*_app.py"):
        found = re.search(r'set_page_config\(page_title="([^"]+)"', f.read_text("utf-8"))
        assert found, f"{f.name} sets no tab title"  # it would keep the previous page's title
        titles[f.name] = found.group(1)
    assert len(set(titles.values())) == len(titles)
    assert "Market dashboard" in titles["eda_app.py"]
