"""Full user-workflow tests for the estimator interface (Streamlit AppTest).

Skipped when the selected model has not been built.
"""

import re

import pandas as pd
import pytest

from hdb import config, selection

from .conftest import html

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
    found = re.search(r'data-testid="estimate-value">\$([\d,]+)<', html(at))
    assert found, "No estimate displayed"
    return int(found.group(1).replace(",", ""))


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


def test_start_page_shows_the_estimate_for_the_default_flat():
    at = _app()
    assert _shown_estimate(at) == round(_expected_price(at))


def test_full_workflow_default_flat_matches_model():
    at = _app()
    at.button(key="go").click().run()
    assert not at.exception
    assert _shown_estimate(at) == round(_expected_price(at))
    text = html(at) + " ".join(m.value for m in at.markdown)
    assert "Likely between" in text and "Pushed the estimate up" in text
    assert "HDB price index used" in text


def test_changed_inputs_prompt_to_re_estimate():
    at = _app()
    at.button(key="go").click().run()
    at.selectbox(key="town").set_value("BEDOK").run()
    assert "Press Estimate a price to use your new choices" in html(at)


def test_new_flat_shows_warning_and_matches_model():
    at = _app()
    at.selectbox(key="town").set_value("BEDOK").run()
    _widget(at, "number_input", "lease_4 ROOM").set_value(2022).run()
    at.button(key="go").click().run()
    assert not at.exception
    text = html(at)
    assert "The newest flats our estimator learned from" in text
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
    text = html(at)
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
    price = _shown_estimate(at)
    assert "What similar flats in Tampines sold for" in html(at)
    assert "The 15 closest sales had a median price of" in html(at)
    at.selectbox(key="town").set_value("BEDOK").run()
    assert "What similar flats in Tampines sold for" in html(at)
    assert _shown_estimate(at) == price


def test_bar_that_stays_in_view_makes_a_new_estimate():
    at = _app()
    at.selectbox(key="q_town").set_value("BEDOK").run()
    assert not at.exception
    assert at.selectbox(key="town").value == "BEDOK"
    assert _shown_estimate(at) == round(_expected_price(at))
    assert "What similar flats in Bedok sold for" in html(at)


def test_steps_follow_the_price_and_add_up_to_it():
    at = _app()
    text = html(at)
    assert "Working out the steps" not in text  # replaced by the finished steps
    est = at.session_state["result"]["estimate"]
    assert est.base_price + est.steps["dollar_effect"].sum() == pytest.approx(est.price)
    assert text.count('class="stair num"') == 1
    _widget(at, "selectbox", "town").set_value("BEDOK").run()
    at.button(key="go").click().run()
    new = at.session_state["result"]["estimate"]
    assert new.price != est.price
    assert new.base_price + new.steps["dollar_effect"].sum() == pytest.approx(new.price)
