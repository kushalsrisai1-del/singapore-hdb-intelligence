"""Smoke test: the Interactive Explorer page runs without errors on the real processed data.

Skipped when the processed data has not been built (e.g. on a fresh clone).
"""

import pytest

from hdb import config

from .conftest import html

pytestmark = pytest.mark.skipif(
    not (config.PROCESSED_DIR / config.RESALE_RECENT_FILE).exists(),
    reason="processed data not built; run `python -m hdb.pipeline`",
)

PAGE = str(config.PROJECT_ROOT / "app" / "echarts_app.py")


def test_explorer_page_runs_without_exceptions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PAGE, default_timeout=120)
    at.run()
    assert not at.exception
    headings = [m.value for m in at.markdown]
    for title in ("### Which towns cost the most?", "### Prices by town and flat type",
                  "### Prices month by month"):
        assert title in headings
    assert sum('class="takeaway"' in m.value for m in at.markdown) == 3


def test_explorer_page_handles_filters_and_empty_selection():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PAGE, default_timeout=120)
    at.run()
    at.multiselect(key="ex_types").set_value(["3 ROOM", "MULTI-GENERATION"]).run()
    at.selectbox(key="ex_heat_year").set_value(1990).run()
    at.selectbox(key="ex_rank_year").set_value(1990).run()
    at.selectbox(key="ex_rank_type").set_value("MULTI-GENERATION").run()
    assert not at.exception


def test_every_chart_has_its_space_before_it_is_drawn():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.run()
    for name in ("rank", "heat", "trend"):
        assert f".st-key-place_{name} {{min-height: " in html(at)
