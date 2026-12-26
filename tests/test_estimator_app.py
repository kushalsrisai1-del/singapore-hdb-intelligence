"""Full user-workflow tests for the estimator interface (Streamlit AppTest).

Skipped when the selected model has not been built.
"""

import re

import pandas as pd
import pytest

from hdb import config, selection

pytestmark = pytest.mark.skipif(not selection.METADATA_PATH.exists(),
                                reason="selected model not built")

APP = str(config.PROJECT_ROOT / "app" / "estimator_app.py")


def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    return at


def _shown_estimate(at) -> int:
    for m in at.markdown:
        found = re.search(r'data-testid="estimate-value">\$([\d,]+)<', m.value)
        if found:
            return int(found.group(1).replace(",", ""))
    raise AssertionError("No estimate displayed")


def _widget(at, kind, key_prefix):
    for w in getattr(at, kind):
        if w.key and w.key.startswith(key_prefix):
            return w
    raise AssertionError(f"{kind} {key_prefix} not found")


def _expected_price(at) -> float:
    """What the model gives for the details currently entered in the form."""
    from hdb import eda
    from hdb.predict import FlatDetails, predict_price
    model, meta = selection.load_selected()
    storey = _widget(at, "selectbox", "storey").value
    lo, hi = (int(x) for x in storey.split(" TO "))
    year = _widget(at, "selectbox", "sale_year").value
    month = _widget(at, "selectbox", f"sale_month_{year}").value
    ft = _widget(at, "selectbox", "flat_type").value
    d = FlatDetails(_widget(at, "selectbox", "town").value, ft,
                    _widget(at, "selectbox", f"flat_model_{ft}").value,
                    float(_widget(at, "number_input", f"area_{ft}").value), lo, hi,
                    int(_widget(at, "number_input", f"lease_{ft}").value),
                    pd.Timestamp(year=year, month=month, day=1))
    price, _ = predict_price(model, d, eda.load_price_index(), meta)
    return price


def test_start_page_shows_placeholder():
    at = _app()
    assert any("Your estimate will appear here" in m.value for m in at.markdown)


def test_full_workflow_default_flat_matches_model():
    at = _app()
    at.button(key="go").click().run()
    assert not at.exception
    assert _shown_estimate(at) == round(_expected_price(at))
    text = " ".join(m.value for m in at.markdown)
    assert "Likely range" in text and "Raised the estimate" in text
    assert "Price index used" in text


def test_changed_inputs_prompt_to_re_estimate():
    at = _app()
    at.button(key="go").click().run()
    at.selectbox(key="town").set_value("BEDOK").run()
    assert any("Press **Estimate price**" in i.value for i in at.info)


def test_new_flat_shows_warning_and_matches_model():
    at = _app()
    at.selectbox(key="town").set_value("BEDOK").run()
    _widget(at, "number_input", "lease_4 ROOM").set_value(2022).run()
    at.button(key="go").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "after the newest flats in the training data" in text
    assert _shown_estimate(at) == round(_expected_price(at))


def test_other_flat_type_and_unusual_area():
    at = _app()
    at.selectbox(key="flat_type").set_value("3 ROOM").run()
    from hdb import eda
    from hdb import estimator as ES
    from hdb import features as F
    _model, meta = selection.load_selected()
    opts = ES.form_options(F.prepare_model_data(eda.load_resale(), eda.load_price_index()), meta)
    shown = _widget(at, "selectbox", "flat_model_3 ROOM").options
    # only flat models actually sold as 3-room flats in 2017-2025
    assert shown == [ES.display_name(m) for m in opts.models_by_type["3 ROOM"]]
    assert "Premium Apartment Loft" not in shown
    _widget(at, "number_input", "area_3 ROOM").set_value(150.0).run()
    at.button(key="go").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "unusual for a 3 room flat" in text
    assert _shown_estimate(at) == round(_expected_price(at))


def test_earliest_sale_month_edge_case():
    at = _app()
    at.selectbox(key="sale_year").set_value(2017).run()
    _widget(at, "selectbox", "sale_month_2017").set_value(1).run()
    at.button(key="go").click().run()
    assert not at.exception
    assert _shown_estimate(at) == round(_expected_price(at))


def test_results_keep_the_details_that_were_estimated():
    """Changing the form must not mix the old estimate with new details."""
    at = _app()
    at.button(key="go").click().run()
    label = at.expander[0].label
    assert "similar sales in Tampines" in label and at.expander[0].proto.expanded
    text = " ".join(m.value for m in at.expander[0].markdown)
    assert "Closest 15 sales" in text and "median price of" in text
    at.selectbox(key="town").set_value("BEDOK").run()
    assert at.expander[0].label == label
