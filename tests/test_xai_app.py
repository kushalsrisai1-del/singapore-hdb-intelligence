"""Smoke test: the XAI preview runs on saved explanation results.

Skipped when `python -m hdb.explain_report` has not been run.
"""

import json

import pytest

from hdb import config

from .conftest import every_part

pytestmark = pytest.mark.skipif(
    not (config.REPORTS_DIR / "xai" / "xai_summary.json").exists(),
    reason="explanation results not built; run `python -m hdb.explain_report`",
)


def test_xai_app_runs_and_explains_every_example():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.PROJECT_ROOT / "app" / "xai_app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 6
    for _ in every_part(at):
        pass
    at.session_state["reason_tab"] = "Explain one flat"
    at.run()
    saved = json.loads((config.REPORTS_DIR / "xai" / "examples.json").read_text("utf-8"))
    assert len(saved) == len(at.selectbox(key="ex").options)
    for name in (e["example"] for e in saved):
        at.selectbox(key="ex").set_value(name).run()
        assert not at.exception, name
        assert any("✓ Yes" in m.value for m in at.markdown), f"additivity check failed: {name}"
