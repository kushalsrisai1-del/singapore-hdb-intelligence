"""The legal notices must appear exactly once on every page, whatever the page does."""

import json
import re
import sys
from datetime import date

import pytest

from hdb import config, selection

APP_DIR = config.PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))
import notices  # noqa: E402

from .conftest import html  # noqa: E402

NON_AFFILIATION = (
    "Independent student project. Not affiliated with or endorsed by HDB or any government "
    "agency. Estimates are not official valuations.")
PRIVACY = (
    "This app does not ask for or store personal data and has no login. The hosting and map "
    "providers may receive technical details such as your IP address.")
PAGES = {"affordability": "affordability_app.py", "lease": "lease_app.py",
         "million": "million_app.py",
         "estimator": "estimator_app.py", "market": "eda_app.py", "models": "ml_app.py",
         "explanations": "xai_app.py", "explorer": "echarts_app.py",
         "about": "about_page.py", "privacy": "privacy_page.py", "terms": "terms_page.py"}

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
    text = html(at)
    assert text.count(NON_AFFILIATION) == 1
    assert text.count("Contains information from the HDB Resale Flat Prices datasets") == 1
    assert text.count(f'<a href="{notices.LICENCE_URL}">') == 1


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
    assert any("No sales match" in w.value for w in at.warning)  # st.stop() reached
    _assert_notices_once(at)
    # the footer waits for this to show
    assert html(at).count('class="page-drawn drawn-market"') == 1


@needs_data
def test_estimator_run_on_its_own_shows_notices_before_and_after_estimate():
    at = _run("estimator_app.py")
    _assert_notices_once(at)
    at.button(key="go").click().run()
    assert not at.exception
    _assert_notices_once(at)


def test_about_page_privacy_wording():
    at = _run("streamlit_app.py")
    at.switch_page("about_page.py").run()
    text = " ".join(" ".join(m.value for m in at.markdown).split())
    assert PRIVACY in text
    assert "does not collect any personal data" not in text


def test_footer_links_to_the_information_pages():
    links = [e.proto.label for e in _run("streamlit_app.py").get("page_link")]
    assert [links.count(name) for name in ("About", "Terms")] == [1, 1]
    assert links.count("Privacy") == 2  # also in the cookie line


def _cookie_notices(at) -> int:
    return sum(m.value == notices.COOKIE_NOTICE for m in at.markdown)


def test_cookie_notice_shows_until_ok_then_stays_closed_on_other_pages():
    at = _run("streamlit_app.py")
    assert _cookie_notices(at) == 1
    at.switch_page("terms_page.py").run()
    assert _cookie_notices(at) == 1  # not closed yet: still there on the next page
    at.button(key="cookie_ok").click().run()
    assert _cookie_notices(at) == 0
    at.switch_page("about_page.py").run()
    assert _cookie_notices(at) == 0
    _assert_notices_once(at)  # the legal notices are not affected


def test_cookie_notice_offers_no_decline_because_the_app_cannot_block_host_cookies():
    at = _run("streamlit_app.py")
    assert [b.label for b in at.button] == ["OK"]
    assert "uses cookies" in notices.COOKIE_NOTICE
    assert len(notices.COOKIE_NOTICE) < 80  # one slim line; the Privacy page has the details


@needs_data
def test_standalone_estimator_shows_cookie_notice():
    at = _run("estimator_app.py")
    assert _cookie_notices(at) == 1
    at.button(key="cookie_ok").click().run()
    assert not at.exception
    assert _cookie_notices(at) == 0


def test_information_pages_state_the_key_facts_and_show_no_email():
    facts = {
        "about_page.py": ["student portfolio project", "not a valuation", "222,066", "3.6%"],
        "privacy_page.py": ["_streamlit_xsrf", "Snowflake", "CARTO", "IP address",
                            "webhooks.fivetran.com", "_ga", "_dd_s", "proxy-tracking-id",
                            "cannot switch these cookies and analytics off", "does not save them",
                            "https://github.com/kushalsrisai1-del"],
        "terms_page.py": ["not official valuations", "not affiliated", "MIT licence",
                          notices.LICENCE_URL],
    }
    at = _run("streamlit_app.py")
    for page, expected in facts.items():
        at.switch_page(page).run()
        assert not at.exception, page
        text = " ".join(" ".join(m.value for m in at.markdown).split())
        for fact in expected:
            assert fact in text, (page, fact)
        assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text), page


@needs_data
def test_footer_shows_after_the_page_and_never_stays_hidden():
    text = html(_run("streamlit_app.py"))
    assert text.count('class="page-drawn drawn-home"') == 1
    assert ":has(.drawn-home)" in text
    assert "show-footer 1ms 6s forwards" in text  # shows by itself if a page never finishes


def test_estimator_run_on_its_own_never_hides_the_footer():
    assert "visibility: hidden" not in html(_run("estimator_app.py"))
