"""Smoke test: the ML evaluation preview runs on the saved training results.

Skipped when `python -m hdb.train` has not been run.
"""

import pytest

from hdb import config

pytestmark = pytest.mark.skipif(
    not (config.REPORTS_DIR / "ml" / "model_comparison.csv").exists(),
    reason="model results not built; run `python -m hdb.train`",
)


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(config.PROJECT_ROOT / "app" / "ml_app.py"), default_timeout=120)


def test_ml_app_runs_for_both_splits_and_all_models():
    at = _app()
    at.run()
    assert not at.exception
    assert len(at.tabs) == 8
    at.radio[0].set_value("validation_2025").run()
    assert not at.exception
    for model in ["baseline", "linear_regression", "random_forest", "gradient_boosting"]:
        at.selectbox[0].set_value(model).run()
        assert not at.exception, model
