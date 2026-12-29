"""Home page: links to every page, the price panel, and a data date that says what it is."""

import json
import re
import shutil
import sys

import pytest

from hdb import config

from .conftest import html

APP_DIR = config.PROJECT_ROOT / "app"


def _home():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    return at


def test_each_card_opens_its_page():
    links = {e.proto.label: e.proto.page for e in _home().get("page_link")}
    for label, page in (("Estimate a price", "estimator"), ("What can I afford?", "affordability"),
                        ("Town prices", "explorer"), ("Price trend", "market"),
                        ("Recent sales", "estimator")):
        assert links[label] == page


def test_first_screen_has_the_title_and_two_buttons():
    at = _home()
    assert '<h1 class="title"><span>SG HDB </span><span>Intelligence</span></h1>' in html(at)
    labels = [e.proto.label for e in at.get("page_link")]
    assert labels.count("Estimate a price") == labels.count("What can I afford?") == 2


def test_footer_says_estimates_are_not_official_valuations():
    assert html(_home()).count("Estimates are not official valuations") == 1


def test_cards_follow_the_chosen_town_and_flat_type():
    at = _home()
    assert "$665,000" in html(at) and "947 sales" in html(at)
    assert "11th highest" in html(at)
    at.selectbox(key="home_town").set_value("QUEENSTOWN").run()
    assert not at.exception
    assert "$1,038,000" in html(at) and "2nd highest" in html(at)
    assert "1 Room" not in at.selectbox(key="home_type").options  # only sold in Bukit Merah


def test_every_town_and_flat_type_can_be_shown():
    from hdb import summaries as S
    sold = S.load(S.AFFORDABILITY)[["town", "flat_type"]].drop_duplicates()
    rare = [("BUKIT MERAH", "1 ROOM"), ("YISHUN", "MULTI-GENERATION"), ("CENTRAL AREA", "2 ROOM"),
            ("BUKIT TIMAH", "EXECUTIVE")]
    at = _home()
    for town, flat_type in rare:
        assert ((sold["town"] == town) & (sold["flat_type"] == flat_type)).any()
        at.selectbox(key="home_town").set_value(town).run()
        at.selectbox(key="home_type").set_value(flat_type).run()
        assert not at.exception, (town, flat_type)


def test_estimate_card_shows_what_the_estimator_page_shows():
    at = _home()
    price = re.search(r'<div class="v">(\$[\d,]+)</div><div class="c">Likely', html(at)).group(1)
    at.switch_page("estimator_app.py").run()
    assert f'data-testid="estimate-value">{price}<' in html(at)


def test_ordinal():
    sys.path.insert(0, str(APP_DIR))
    import home_page
    assert [home_page.ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"]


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
    at = _home()
    at.switch_page("about_page.py").run()
    assert any(expected in m.value for m in at.markdown)


def test_every_page_sets_its_own_browser_tab_title():
    titles = {}
    for f in APP_DIR.glob("*_app.py"):
        found = re.search(r'set_page_config\(page_title="([^"]+)"', f.read_text("utf-8"))
        assert found, f"{f.name} sets no tab title"  # it would keep the previous page's title
        titles[f.name] = found.group(1)
    assert len(set(titles.values())) == len(titles)
    assert "Price trends" in titles["eda_app.py"]
