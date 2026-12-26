"""Affordability, Lease decay, Million-dollar flats and the Home summary (Streamlit AppTest)."""

import re

import pytest

from hdb import config
from hdb import summaries as S

APP_DIR = config.PROJECT_ROOT / "app"
LIGHT_PAGES = ["affordability_app.py", "lease_app.py", "million_app.py"]


def _open(page=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=120)
    at.run()
    if page:
        at.switch_page(page)
        at.run()
    assert not at.exception
    return at


def _text(at):
    return " ".join(m.value for m in at.markdown)


@pytest.mark.parametrize("page", [None, *LIGHT_PAGES])
def test_light_pages_never_load_the_full_sales_table(monkeypatch, page):
    import streamlit as st

    from hdb import eda
    st.cache_resource.clear()

    def refuse(*a, **k):
        raise AssertionError("this page must use the small summary files")

    monkeypatch.setattr(eda, "load_resale", refuse)
    _open(page)


def test_affordability_follows_the_budget():
    at = _open("affordability_app.py")
    for budget in (600_000, 350_000):
        at.number_input(key="budget").set_value(budget).run()
        assert not at.exception
        want = S.within_budget(S.load(S.AFFORDABILITY), budget)
        assert f"{(want['share_pct'] >= 50).sum()} of {len(want)}" in _text(at)
        assert f"{want['sales_within'].sum():,} of {want['sales'].sum():,} sales" in _text(at)


def test_affordability_filters_types_rounds_down_and_handles_no_match():
    at = _open("affordability_app.py")
    at.multiselect(key="types").set_value(["EXECUTIVE"])
    at.number_input(key="budget").set_value(203_000).run()
    assert not at.exception
    assert "$200,000" in _text(at)
    assert any("No town and flat type" in i.value for i in at.info)


def test_lease_page_every_choice_and_wording():
    at = _open("lease_app.py")
    table = S.load(S.LEASE).set_index(["flat_type", "lease_band"])["difference_pct"]
    assert f"{table[(S.ALL, 'Under 50')]:+.1f}%" in _text(at)
    assert at.selectbox(key="flat_type").options == [
        "All flat types", "2 Room", "3 Room", "4 Room", "5 Room"]
    for value in ("2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", S.ALL):
        at.selectbox(key="flat_type").set_value(value).run()
        assert not at.exception, value
    assert "not a forecast" in _text(at)


def test_million_page_choices():
    at = _open("million_app.py")
    years = S.million_by_year(S.load(S.MILLION))
    assert f"{int(years['million_sales'].iloc[-1]):,}" in _text(at)
    assert "2026 (Jan–Nov)" in _text(at)  # the unfinished year is labelled
    at.selectbox(key="town").set_value("PUNGGOL").run()
    at.selectbox(key="year").set_value(int(years["year"].min())).run()
    at.segmented_control(key="measure").set_value("Share of all resales").run()
    assert not at.exception


def test_home_shows_the_monthly_summary():
    at = _open()
    want = S.monthly_sentences(S.load(S.MONTHLY))
    shown = _text(at).replace("\\$", "$")
    assert want and all(s in shown for s in want)
    assert not re.search(r"(?<!\\)\$[\d]", " ".join(
        m.value for m in at.markdown if "were resold" in m.value))  # "$" is escaped
