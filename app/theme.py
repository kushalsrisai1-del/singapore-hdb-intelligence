"""Light and dark look shared by every page: colours, page styling, charts and the switch.

Streamlit itself knows two themes (.streamlit/config.toml). `mode()` asks it which one the
visitor sees, so tables, boxes, charts and maps always change together. Pages must read colours
through `c()` on every run and never store them when a module is imported.
"""

from __future__ import annotations

import time
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

IN_FULL_APP = "_notices_shown_by_full_app"  # set by notices.render()
FONT = "Source Sans, Segoe UI, sans-serif"
FLAT_TYPE_ORDER = ["1 ROOM", "2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE",
                   "MULTI-GENERATION"]

PALETTES = {
    # Blue ink on white, from the daytime picture
    "light": {
        "bg": "#fefefe", "surface": "#f3f5fa", "line": "#d9dfee", "grid": "#e6eaf3",
        "text": "#0e2260", "text2": "#3f4d78", "muted": "#5a6789",
        "accent": "#1f45b0", "accent_soft": "#a9bbe8", "second": "#b4590a",
        "good": "#0f766e", "bad": "#c62828", "bad_soft": "#f0a3a0", "neutral": "#8a9bc0",
        "note": "#eef2fb", "caution": "#fdf4e7", "on_accent": "#ffffff",
        "scale": ["#d3def7", "#a3b7ea", "#5577cf", "#1f45b0", "#0e2260"],
        "diverging": ["#b4590a", "#f6f6f8", "#1f45b0"],
        "low_high": ["#1f5fd0", "#d5d9e6", "#c62828"],
        "flats": ["#b9c3d9", "#8a9bc0", "#4f9fc9", "#1f45b0", "#0e2260", "#c2790c", "#7a4a05"],
        # Bands, shapes and small bars of the picture-like charts
        "title": "#0b1c5c", "ink": "#1f45b0", "on": "#ffffff", "on2": "#cfdbfa",
        "dim": "#5474cb", "mid": "#a9c0f7", "lit": "#ffd45c", "hill": "#1f45b0",
        "hilltop": "#1f45b0", "below": "#6484dc", "vol": "#a9bbe8", "sky": "#dfe7fa",
        "land": "#dde3ef", "shapes": ["#a9bbe8", "#6484dc", "#4f74cf", "#1f45b0", "#0e2260"],
        "map_style": "carto-positron", "more": "Darker",
    },
    # Navy evening with lit windows, from the evening picture
    "dark": {
        "bg": "#010f32", "surface": "#0b1d49", "line": "#24376b", "grid": "#1a2c5c",
        "text": "#eef2ff", "text2": "#bcc7e6", "muted": "#97a5cc",
        "accent": "#f2c14e", "accent_soft": "#8a7642", "second": "#7eb0f5",
        "good": "#5cc8a8", "bad": "#ff8a80", "bad_soft": "#a35560", "neutral": "#6d7fae",
        "note": "#0b1d49", "caution": "#1c2547", "on_accent": "#010f32",
        "scale": ["#30457f", "#5a6386", "#95855f", "#d3a84a", "#ffe08f"],
        "diverging": ["#7eb0f5", "#14265a", "#f2c14e"],
        "low_high": ["#6aa8ff", "#cdd6f0", "#ff7b72"],
        "flats": ["#56679a", "#8b9bc8", "#6fc0e0", "#f2c14e", "#fff0c4", "#ef9457", "#c98bd0"],
        "title": "#fff6e0", "ink": "#0d2459", "on": "#eef2ff", "on2": "#b9c7ec",
        "dim": "#2f4d8f", "mid": "#7ea6ea", "lit": "#ffd45c", "hill": "#274a8f",
        "hilltop": "#f2c14e", "below": "#6f93d8", "vol": "#3c5fa8", "sky": "#14285c",
        "land": "#1b2f66", "shapes": ["#3c5fa8", "#6f93d8", "#4f78c4", "#93b4f0", "#f2c14e"],
        "map_style": "carto-darkmatter", "more": "Brighter",
    },
}


def mode() -> str:
    """The theme the visitor's browser reports. Light until it is known (and in tests)."""
    return "dark" if st.context.theme.type == "dark" else "light"


def c(name: str):
    return PALETTES[mode()][name]


def flat_colors() -> dict[str, str]:
    return dict(zip(FLAT_TYPE_ORDER, c("flats"), strict=True))


def series() -> list[str]:
    """Colours for lines or bars that have no fixed meaning, such as a choice of towns."""
    return [c("accent"), c("second"), c("good"), c("bad"), c("flats")[2], c("neutral"),
            c("flats")[6], c("text")]


# ---------------------------------------------------------------- page styling

_STYLES = Path(__file__).resolve().parent / "styles"
_ARROW = ("url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' "
          "height='16' fill='none' stroke='%23{}' stroke-width='1.5' stroke-linecap='round' "
          "stroke-linejoin='round'%3E%3Cpath d='M4 12 12 4M5.5 4H12v6.5'/%3E%3C/svg%3E\")")


def css(*names: str) -> None:
    """Add style files from app/styles to the page."""
    st.html("<style>" + "".join((_STYLES / f"{n}.css").read_text("utf-8") for n in names)
            + "</style>")


def apply() -> None:
    """Colour variables and the shared look. Drawn once per page, before its content."""
    dark = mode() == "dark"
    colours = " ".join(f"--{k}: {v};" for k, v in PALETTES[mode()].items()
                       if isinstance(v, str) and v.startswith("#"))
    st.html(f"<style>:root {{{colours} --day: {int(not dark)}; --night: {int(dark)}; "
            f"--arrow: {_ARROW.format(c('text').lstrip('#'))};}}</style>")
    css("shared")


def page(*styles: str) -> None:
    """Start of a page: its style files. When a page file is run on its own, the full app has
    not drawn the shared look yet, so draw it here."""
    if not st.session_state.get(IN_FULL_APP):
        apply()
    css(*styles)


def pictures(name: str) -> str:
    """The light and the dark picture on top of each other, so changing is a soft crossfade."""
    return "".join(
        f'<div class="pic {kind}" style="background-image: url(app/static/{name}-{kind}.webp)">'
        "</div>" for kind in ("light", "dark"))


# ---------------------------------------------------------------- charts

def style(fig: go.Figure, height: int, legend: bool = True, title: str | None = None
          ) -> go.Figure:
    text, muted = c("text"), c("muted")
    fig.update_layout(
        template="plotly_dark" if mode() == "dark" else "plotly_white", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50 if title else 30, b=10),
        title=dict(text=title, x=0, font=dict(size=15, color=text)) if title else None,
        font=dict(family=FONT, size=13, color=text), colorway=series(),
        hoverlabel=dict(bgcolor=c("surface"), bordercolor=c("line"),
                        font=dict(family=FONT, size=13, color=text)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="")
        if legend else None, showlegend=legend)
    fig.update_xaxes(title_font=dict(size=13, color=muted), gridcolor=c("grid"),
                     linecolor=c("line"), zerolinecolor=c("line"))
    fig.update_yaxes(title_font=dict(size=13, color=muted), gridcolor=c("grid"),
                     linecolor=c("line"), zerolinecolor=c("line"))
    return fig


def show(fig: go.Figure, height: int = 420, legend: bool = True, title: str | None = None,
         key: str | None = None) -> None:
    # theme=None: the colours above are final. Streamlit's own chart theme would replace some.
    st.plotly_chart(style(fig, height, legend, title), width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "displayModeBar": False})


# ---------------------------------------------------------------- the switch

# Sends the message Streamlit accepts for changing its theme, with the colours from config.toml.
# If the page does not react (the message is only accepted from known addresses, so not on
# localhost), the page is reloaded instead. Either way the choice is saved where Streamlit keeps
# its own theme setting.
_SWITCH_JS = """
const NAMES = {light: "Light", dark: "Dark"};
let chosen = null;  // the button just pressed, until the page has its new colours
const LAPTOP = window.matchMedia("(min-width: 901px)");  // the same width as in styles/frame.css
const width = () => LAPTOP.matches ? "wide" : "narrow";

function currentMode() {
  const app = document.querySelector(".stApp");
  const rgb = getComputedStyle(app).backgroundColor.match(/[\\d.]+/g).map(Number);
  return (rgb[0] * 299 + rgb[1] * 587 + rgb[2] * 114) / 1000 < 128 ? "dark" : "light";
}

function remember(mode, pages) {
  // Streamlit stores the theme per page address, so save it for each page of this app.
  const here = window.location.pathname.replace(/\\/+$/, "");
  const last = here.split("/").pop();
  const base = pages.includes(last) ? here.slice(0, -last.length) : here + "/";
  try {
    for (const page of ["", ...pages])
      localStorage.setItem(`stActiveTheme-${base}${page}-v2`, JSON.stringify(NAMES[mode]));
  } catch (e) { /* private browsing: the choice lasts until the page is closed */ }
}

export default function ({ parentElement, data, setStateValue }) {
  const buttons = parentElement.querySelectorAll("button");
  const paint = (mode) => buttons.forEach(
    (b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
  if (!data.styled) {  // tell the server when the page has its styling (see wait_for_styling)
    const check = async () => {
      if (!getComputedStyle(document.documentElement).getPropertyValue("--pad"))
        return setTimeout(check, 20);
      const home = !data.pages.includes(window.location.pathname.split("/").filter(Boolean).pop());
      if (home) await Promise.race([  // or the big title changes its shape when the font arrives
        document.fonts.load('600 40px "Source Serif"').catch(() => null),
        new Promise((done) => setTimeout(done, 700))]);
      setStateValue("styled", width());
    };
    check();
  }
  LAPTOP.onchange = () => setStateValue("styled", width());  // the window was resized
  if (chosen === data.mode) chosen = null;
  paint(chosen || currentMode());

  buttons.forEach((b) => {
    b.onclick = () => {
      const mode = b.dataset.mode;
      if (mode === currentMode()) return remember(mode, data.pages);
      chosen = mode;
      paint(mode);
      // Streamlit rewrites its saved setting as soon as it accepts the message. The first
      // full redraw can take a few seconds on a slow device, so do not judge by the colours.
      const key = `stActiveTheme-${window.location.pathname}-v2`;
      const saved = () => { try { return localStorage.getItem(key); } catch (e) { return null; } };
      try { localStorage.setItem(key, '"waiting"'); } catch (e) { /* storage is blocked */ }
      window.postMessage({stCommVersion: 1, type: "SET_CUSTOM_THEME_CONFIG",
        themeName: "HDB " + NAMES[mode], themeInfo: data.themes[mode]}, window.location.origin);
      let waited = 0;
      const timer = setInterval(() => {
        waited += 50;
        const done = currentMode() === mode;
        const ignored = waited >= 1000 && saved() === '"waiting"';
        if (!done && !ignored && waited < 15000) return;
        clearInterval(timer);
        remember(mode, data.pages);
        if (done) setStateValue("mode", mode);  // redraw charts and maps in the new colours
        else window.location.reload();
      }, 50);
    };
  });
}
"""
_SWITCH_HTML = """
<div class="switch" role="group" aria-label="Colours">
  <button type="button" data-mode="light">
    <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path
      d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7
      6.3l1.4-1.4"/></svg><span>Light</span></button>
  <button type="button" data-mode="dark">
    <svg viewBox="0 0 24 24" aria-hidden="true"><path
      d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"/></svg><span>Dark</span></button>
</div>
"""
_SWITCH_CSS = """
.switch {display: inline-flex; padding: 2px; border-radius: 8px;
  background: var(--st-secondary-background-color);}
button {display: flex; align-items: center; gap: 4px; height: 32px; padding: 0 10px; border: 0;
  border-radius: 6px; background: transparent; color: var(--st-text-color); cursor: pointer;
  font: 500 14px var(--st-font); opacity: 0.75;
  transition: background-color 150ms cubic-bezier(0.22, 1, 0.36, 1), opacity 150ms;}
button:hover {opacity: 1;}
button[aria-pressed="true"] {background: var(--st-background-color); opacity: 1;}
button:focus-visible {outline: 2px solid var(--st-primary-color); outline-offset: 1px;}
svg {width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.5;
  stroke-linecap: round; stroke-linejoin: round;}
"""
_switch = st.components.v2.component("hdb_theme_switch", html=_SWITCH_HTML, css=_SWITCH_CSS,
                                     js=_SWITCH_JS)


def _streamlit_theme(name: str) -> dict:
    """One of the two themes in config.toml, in the form Streamlit's web page expects."""
    options = ("primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor",
               "linkColor", "borderColor")

    def read(section: str) -> dict:
        found = {o: st.get_option(f"{section}.{o}") for o in options}
        return {o: v for o, v in found.items() if v}

    return read(f"theme.{name}") | {
        "base": 1 if name == "dark" else 0, "bodyFont": st.get_option("theme.font"),
        "baseRadius": st.get_option("theme.baseRadius"),
        "showWidgetBorder": st.get_option("theme.showWidgetBorder"),
        "sidebar": read(f"theme.{name}.sidebar")}


def switch(pages: list[str]) -> None:
    """Light and Dark buttons at the top right of every page. `pages`: the page addresses."""
    with st.container(key="theme_switch"):
        st.html("<style>.st-key-theme_switch {position: fixed; top: 12px; right: 56px; "
                "width: auto; z-index: 999991; gap: 0;}</style>")
        _switch(key="theme_mode", data={
            "mode": mode(), "pages": pages, "styled": bool(st.session_state.get(_STYLED)),
            "themes": {name: _streamlit_theme(name) for name in PALETTES}},
                on_mode_change=lambda: None, on_styled_change=_styling_arrived,
                width="content", height="content")


# ---------------------------------------------------------------- first view

_STYLED = "_styled"
_WIDTH = "_width"
STYLING_WAIT = 5.0  # seconds at most; a normal browser answers in under one


def _styling_arrived() -> None:
    st.session_state[_STYLED] = True
    st.session_state[_WIDTH] = st.session_state["theme_mode"].styled


def is_phone() -> bool:
    """The browser says its page is narrow. False until it is known (and in tests)."""
    return st.session_state.get(_WIDTH) == "narrow"


def wait_for_styling() -> None:
    """First view of a visit: draw the content only when the browser has the styling.

    Without this, a slow phone shows the plain page first and then jumps to the designed one.
    The browser's answer starts a new run, which ends this one at the next `place.empty()`. If
    no answer comes, the page is drawn anyway.
    """
    place = st.empty()  # always drawn, so the elements after it keep their position
    if st.session_state.get(_STYLED):
        return
    end = time.monotonic() + STYLING_WAIT
    while time.monotonic() < end:
        time.sleep(0.02)
        place.empty()
    st.session_state[_STYLED] = True
