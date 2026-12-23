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
    for model in ["baseline", "linear_regression", "random_forest", "gradient_boosting",
                  "gradient_boosting_8_inputs"]:
        at.selectbox[0].set_value(model).run()
        assert not at.exception, model


def test_current_8_input_model_is_the_default_and_in_the_headline_numbers():
    at = _app()
    at.run()
    assert at.selectbox[0].value == "gradient_boosting_8_inputs"
    text = " ".join(m.value for m in at.markdown)
    assert "$31,221" in text  # 2026 test error of the current model
    assert "complete months only: Jan–Nov" in text
    assert any("Earlier study" in m.value for m in at.markdown)  # Experiments tab label
