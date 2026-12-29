"""The menu and the plain wording: approved names, no unexplained technical words."""

import ast
import re
import sys

import pytest

from hdb import config

APP_DIR = config.PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))
import words  # noqa: E402

from .conftest import every_part  # noqa: E402

PAGES = {
    "": None, "estimator": "estimator_app.py", "affordability": "affordability_app.py",
    "explorer": "echarts_app.py", "market": "eda_app.py", "lease": "lease_app.py",
    "million": "million_app.py", "models": "ml_app.py", "explanations": "xai_app.py",
    "about": "about_page.py", "privacy": "privacy_page.py", "terms": "terms_page.py"}
# Words a newcomer would not know. They may only appear under "Technical names".
JARGON = (r"\bMAE\b|\bRMSE\b|R²|\bSHAP\b|\bpsm\b|\bsqm\b|\bstorey\b|\bresiduals?\b|\bbacktest|"
          r"\bbaseline\b|\bnominal\b|\bpercentile|\bconfound|\bcorrelation|\blease decay\b|"
          r"\bremaining lease\b|\btraining data\b|\bvalidation\b(?! process)|\bmodel\b|\bmodels\b|"
          r"\bfeatures?\b|\binputs?\b|\btransactions?\b|\blike-for-like\b|\bmiddle price\b")
# Full names with a plain meaning beside them, and HDB's own words that are explained
ALLOWED = [words.MAE, words.RMSE, words.R2, words.SHAP, words.PSM, words.DESIGN_HELP,
           "The full name of this number is Spearman correlation", "Model A"]  # an HDB design


def _open(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=180)
    at.run()
    if page:
        at.switch_page(page).run()
    if page == "estimator_app.py":
        at.button(key="go").click().run()
    assert not at.exception
    return at


def _visible(at) -> str:
    technical = {m.value for e in at.expander if e.label == "Technical names" for m in e.markdown}
    parts = [m.value for m in at.markdown if m.value not in technical]
    parts += [h.proto.body for h in at.get("html") if "<style>" not in h.proto.body]
    parts += [x.value for kind in (at.caption, at.info, at.warning, at.title) for x in kind]
    parts += [e.label for e in at.expander] + [t.label for t in at.tabs]
    for kind in (at.selectbox, at.multiselect, at.number_input, at.button, at.radio, at.toggle):
        parts += [w.label for w in kind]
    for chart in at.get("plotly_chart"):  # axis titles and legend names
        spec = chart.proto.spec
        parts += re.findall(r'"title":\{"text":"([^"]*)"', spec)
        parts += re.findall(r'"name":"([^"]*)"', spec)
    return re.sub(r"<[^>]+>|\[([^\]]*)\]\([^)]*\)", " ", " ".join(parts))


def test_menu_has_the_approved_names_and_addresses():
    at = _open(None)
    names = {p["url_pathname"]: p["page_name"] for p in at._registered_pages.values()}
    source = ast.parse((APP_DIR / "streamlit_app.py").read_text("utf-8"))
    menu = next(ast.literal_eval(n.value) for n in source.body if isinstance(n, ast.Assign)
                and n.targets[0].id == "MENU")
    menu["Information"] = ["about", "privacy", "terms"]
    order = [(k, "" if k == "home" else k) for keys in menu.values() for k in keys]
    where = {k: section for section, keys in menu.items() for k in keys}
    shown = {path: (where[key], names[path]) for key, path in order}
    assert len(shown) == len(names)  # every page is in the menu
    assert shown == {
        "": ("", "Home"),
        "estimator": ("Buying", "Estimate a price"),
        "affordability": ("Buying", "What can I afford?"),
        "explorer": ("Buying", "Compare towns"),
        "market": ("Market", "Price trends"),
        "lease": ("Market", "Lease left on a flat"),
        "million": ("Market", "Million-dollar flats"),
        "models": ("How it works", "How accurate is it?"),
        "explanations": ("How it works", "How the price is worked out"),
        "about": ("Information", "About"),
        "privacy": ("Information", "Privacy"),
        "terms": ("Information", "Terms")}


@pytest.mark.parametrize("name", PAGES)
def test_no_technical_words_outside_technical_names(name):
    text = " ".join(_visible(part) for part in every_part(_open(PAGES[name])))
    for ok in ALLOWED:
        text = text.replace(ok, "")
    found = {text[max(0, m.start() - 40):m.end() + 25]
             for m in re.finditer(JARGON, text, re.IGNORECASE)}
    assert not found


@pytest.mark.parametrize("name", ["explorer", "affordability", "lease", "million", "market",
                                  "models", "explanations"])
def test_every_chart_has_labelled_axes(name):
    import json
    specs = {c.proto.spec for part in every_part(_open(PAGES[name]))
             for c in part.get("plotly_chart")}
    for spec in specs:
        layout = json.loads(spec)["layout"]
        if "map" in layout and layout.get("map", {}).get("center"):
            continue  # maps have no axes
        for axis in ("xaxis", "yaxis"):
            if axis == "xaxis" and "Price level (start = 100)" in spec:
                continue  # approved look: the years need no name
            assert layout[axis].get("title", {}).get("text"), (name, axis, layout.get("title"))


def test_details_have_one_plain_name_each():
    from hdb.explain import FEATURE_LABELS
    assert set(words.DETAILS) == set(FEATURE_LABELS)
    assert len(set(words.DETAILS.values())) == len(words.DETAILS)
