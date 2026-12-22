"""The legal notices must appear exactly once on every page, whatever the page does."""

import json
import sys
from datetime import date

import pytest

from hdb import config, selection

APP_DIR = config.PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))
import notices  # noqa: E402

NON_AFFILIATION = (
    "Independent student project. Not affiliated with or endorsed by HDB or any government "
    "agency. Estimates are not official valuations.")
PRIVACY = (
    "This app does not ask for or store personal data and has no login. The hosting and map "
    "providers may receive technical details such as your IP address.")
PAGES = {"estimator": "estimator_app.py", "market": "eda_app.py", "models": "ml_app.py",
         "explanations": "xai_app.py", "explorer": "echarts_app.py"}

needs_data = pytest.mark.skipif(
    not (config.PROCESSED_DIR / config.RESALE_RECENT_FILE).exists()
    or not selection.METADATA_PATH.exists(),
    reason="processed data or selected model not built")


def _run(name: str):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / name), default_timeout=180)
    at.run()
    assert not at.exception
    return at


def _assert_notices_once(at) -> None:
    captions = [c.value for c in at.caption]
    assert captions.count(NON_AFFILIATION) == 1
    assert captions.count(notices.attribution(notices.access_date())) == 1


def _write_manifest(path, *stamps):
    path.write_text(json.dumps({f"d{i}": {"downloaded_at": s} for i, s in enumerate(stamps)}),
                    encoding="utf-8")
    return path


def test_access_date_is_latest_download_in_singapore_time(tmp_path):
    # 17:30 UTC on 1 Jan is already 2 Jan in Singapore
    m = _write_manifest(tmp_path / "m.json", "2026-12-15T05:06:02+00:00",
                        "2027-01-01T17:30:00+00:00")
    assert notices.access_date(m) == date(2027, 1, 2)


def test_attribution_wording_and_clickable_licence():
    text = notices.attribution(date(2027, 1, 2))
    assert text == (
        "Contains information from the HDB Resale Flat Prices datasets, the HDB Resale Price "
        "Index and the URA Master Plan 2019 Planning Area Boundary, accessed from data.gov.sg "
        "on 2 January 2027, made available under the terms of the [Singapore Open Data Licence "
        "version 1.0](https://data.gov.sg/open-data-licence) "
        "(https://data.gov.sg/open-data-licence).")


@needs_data
def test_every_page_shows_notices_once():
    at = _run("streamlit_app.py")
    registered = {p["url_pathname"] or "home" for p in at._registered_pages.values()}
    assert registered == {"home", *PAGES}  # a new page must be added to this test
    _assert_notices_once(at)
    for page in PAGES.values():
        at.switch_page(page).run()
        assert not at.exception, page
        _assert_notices_once(at)
        at.run()  # a rerun (any widget click) must not drop or repeat them
        _assert_notices_once(at)


@needs_data
def test_notices_survive_a_page_that_stops_early_in_the_full_app():
    at = _run("streamlit_app.py")
    at.switch_page("eda_app.py").run()
    at.slider(key="f_years").set_value((1990, 1990)).run()
    at.multiselect(key="f_types").set_value(["MULTI-GENERATION"]).run()
    assert any("No transactions match" in w.value for w in at.warning)  # st.stop() reached
    _assert_notices_once(at)


@needs_data
def test_estimator_run_on_its_own_shows_notices_before_and_after_estimate():
    at = _run("estimator_app.py")  # this first view ends in st.stop()
    _assert_notices_once(at)
    at.button(key="go").click().run()
    assert not at.exception
    _assert_notices_once(at)


def test_home_privacy_wording():
    at = _run("streamlit_app.py")
    text = " ".join(m.value for m in at.markdown)
    assert PRIVACY in text
    assert "does not collect any personal data" not in text
