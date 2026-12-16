"""Smoke test: the EDA app runs without errors on the real processed data.

Skipped when the processed data has not been built (e.g. on a fresh clone).
"""

import pytest

from hdb import config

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
    assert any("Singapore HDB Resale Market" in m.value for m in at.markdown)
    assert len(at.tabs) == 6


def test_eda_app_handles_filter_with_no_matches():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.PROJECT_ROOT / "app" / "eda_app.py"),
                           default_timeout=120)
    at.run()
    at.slider[0].set_value((1990, 1990)).run()
    at.multiselect[0].set_value(["MULTI-GENERATION"]).run()
    assert not at.exception


def test_eda_app_single_partial_year():
    """Only 2026 selected: no complete year exists, app must still render."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.PROJECT_ROOT / "app" / "eda_app.py"),
                           default_timeout=120)
    at.run()
    at.slider[0].set_value((2026, 2026)).run()
    assert not at.exception
