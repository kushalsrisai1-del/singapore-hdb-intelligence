"""Smoke test: the EDA app runs without errors on the real processed data.

Skipped when the processed data has not been built (e.g. on a fresh clone).
"""

import pytest

from hdb import config

from .conftest import every_part, html

pytestmark = pytest.mark.skipif(
    not (config.PROCESSED_DIR / config.RESALE_RECENT_FILE).exists(),
    reason="processed data not built; run `python -m hdb.pipeline`",
)


def test_eda_app_runs_without_exceptions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.PROJECT_ROOT / "app" / "eda_app.py"),
                           default_timeout=120)
    at.run()
    assert not at.exception
    assert "<h1>Price trends</h1>" in html(at)
    assert len(at.tabs) == 5
    for _ in every_part(at):
        pass


def test_eda_app_handles_filter_with_no_matches():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.PROJECT_ROOT / "app" / "eda_app.py"),
                           default_timeout=120)
    at.run()
    at.slider(key="f_years").set_value((1990, 1990)).run()
    at.multiselect(key="f_types").set_value(["MULTI-GENERATION"]).run()
    assert not at.exception


def test_eda_app_single_partial_year():
    """Only 2026 selected: no complete year exists, app must still render."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.PROJECT_ROOT / "app" / "eda_app.py"),
                           default_timeout=120)
    at.run()
    at.slider(key="f_years").set_value((2026, 2026)).run()
    assert not at.exception
    assert "not complete" in html(at) or "still being recorded" in html(at)
    for _ in every_part(at):
        pass


def test_rarely_sold_flats_do_not_break_the_page():
    """Some months have no sale of these flats; the years are complete all the same."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.PROJECT_ROOT / "app" / "eda_app.py"),
                           default_timeout=120)
    at.run()
    at.multiselect(key="f_types").set_value(["MULTI-GENERATION"]).run()
    assert not at.exception
    assert "Median price in 2025<" in html(at)
    at.multiselect(key="f_towns").set_value(["BUKIT TIMAH"]).run()
    assert not at.exception
    at.multiselect(key="f_types").set_value(["1 ROOM"]).run()
    assert any("No sales match" in w.value for w in at.warning)
    at.button[-1].click().run()  # Show everything again
    assert not at.exception and not at.warning
