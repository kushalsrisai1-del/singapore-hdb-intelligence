"""The app's slimmed-down sales table must hold exactly the same values as the full one."""

import sys

import pandas as pd
import pytest

from hdb import config, eda

sys.path.insert(0, str(config.PROJECT_ROOT / "app"))
import shared_data  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (config.PROCESSED_DIR / config.RESALE_RECENT_FILE).exists(),
    reason="processed data not built; run `python -m hdb.pipeline`",
)


def test_dashboard_table_equals_full_table_for_its_columns():
    slim = shared_data.resale_complete_months()
    full = eda.complete_months(eda.load_resale())
    assert list(slim.columns) == shared_data.DASHBOARD_COLUMNS
    # same rows, row labels, order, types and values
    pd.testing.assert_frame_equal(slim, full[shared_data.DASHBOARD_COLUMNS])
    assert not slim["is_partial_month"].any()


def test_app_keeps_a_single_copy_of_the_sales_table():
    assert shared_data.resale_complete_months() is shared_data.resale_complete_months()
    assert not hasattr(shared_data, "resale")  # the copy with the partial month is not cached
