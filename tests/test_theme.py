"""Light and dark look: both complete, readable, and equal to Streamlit's own theme settings."""

import re
import sys
import tomllib

import pytest

from hdb import config

APP_DIR = config.PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))
import theme  # noqa: E402

from .conftest import every_part  # noqa: E402

SETTINGS = tomllib.loads((config.PROJECT_ROOT / ".streamlit" / "config.toml").read_text("utf-8"))
MODES = list(theme.PALETTES)


def _luminance(colour: str) -> float:
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _app(page: str, mode: str):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=180)
    at.context["theme"] = mode
    at.run()
    if page:
        at.switch_page(page).run()
    assert not at.exception
    return at


def test_both_modes_define_the_same_colours():
    assert theme.PALETTES["light"].keys() == theme.PALETTES["dark"].keys()


@pytest.mark.parametrize("mode", MODES)
def test_text_is_readable(mode):
    p = theme.PALETTES[mode]
    for text in ("text", "text2", "muted", "accent", "good", "bad"):
        for behind in ("bg", "surface"):
            assert contrast(p[text], p[behind]) >= 4.5, (text, behind)
    assert contrast(p["on_accent"], p["accent"]) >= 4.5
    assert contrast(p["text"], p["caution"]) >= 4.5


@pytest.mark.parametrize("mode", MODES)
def test_page_colours_equal_the_streamlit_settings(mode):
    p, s = theme.PALETTES[mode], SETTINGS["theme"][mode]
    assert (p["bg"], p["text"], p["accent"], p["surface"]) == (
        s["backgroundColor"], s["textColor"], s["primaryColor"], s["secondaryBackgroundColor"])


@pytest.mark.parametrize("name, mode", [("hero-light", "light"), ("hero-dark", "dark"),
                                        ("hero-light-phone", "light"),
                                        ("hero-dark-phone", "dark")])
def test_picture_is_small_and_its_sky_matches_the_page(name, mode):
    from PIL import Image
    path = APP_DIR / "static" / f"{name}.webp"
    assert path.stat().st_size < 600_000
    sky = Image.open(path).convert("RGB").getpixel((20, 200))
    page = [int(theme.PALETTES[mode]["bg"][i:i + 2], 16) for i in (1, 3, 5)]
    assert all(abs(a - b) <= 4 for a, b in zip(sky, page, strict=True))


def test_no_page_keeps_its_own_colours():
    for path in (*APP_DIR.glob("*.py"), *APP_DIR.glob("styles/*.css")):
        if path.name != "theme.py":
            assert not re.findall(r"#[0-9a-fA-F]{6}\b", path.read_text("utf-8")), path.name


@pytest.mark.parametrize("page", ["", "affordability_app.py", "lease_app.py", "million_app.py",
                                  "estimator_app.py", "eda_app.py", "ml_app.py", "xai_app.py",
                                  "echarts_app.py"])
def test_every_page_draws_its_charts_in_the_dark_colours(page):
    at = _app(page, "dark")
    charts = {c.proto.spec for part in every_part(at) for c in part.get("plotly_chart")}
    assert charts or page in ("", "echarts_app.py", "estimator_app.py")  # Apache ECharts
    for spec in charts:
        assert theme.PALETTES["dark"]["text"] in spec
        assert theme.PALETTES["light"]["accent"] not in spec


def test_first_view_waits_for_the_styling_only_once_and_not_forever():
    at = _app("", "light")
    assert at.session_state["_styled"] is True  # drawn although no browser answered
    at.run()
    assert not at.exception


@pytest.mark.parametrize("page", ["affordability_app.py", "lease_app.py", "million_app.py",
                                  "eda_app.py", "ml_app.py"])
def test_controls_at_the_side_are_open_on_a_laptop_and_closed_on_a_phone(page):
    """Streamlit switches off everything in a closed list, so on a laptop, where the list has no
    button to open it, a closed one would show controls that ignore every click."""
    at = _app(page, "light")
    assert at.expander[0].proto.expanded
    at.session_state["_width"] = "narrow"
    at.run()
    assert not at.exception
    assert not at.expander[0].proto.expanded


def test_the_page_width_that_opens_the_controls_is_the_one_in_the_design():
    frame = (APP_DIR / "styles" / "frame.css").read_text("utf-8")
    assert "(min-width: 901px)" in theme._SWITCH_JS
    laptop = frame.split("@media (min-width: 901px) {")[1].split("@media")[0]
    assert ".st-key-filters summary {display: none;}" in laptop
