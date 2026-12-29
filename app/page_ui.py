"""Frame and small helpers shared by the inner pages: header, controls, cells and notes.

A page is built as: `header()`, then either `side_by_side()` (controls that stay in view at the
left, results at the right) or `full()`. Results sit in `cell()`s that share their borders.
"""

from __future__ import annotations

from contextlib import contextmanager

import plotly.graph_objects as go
import streamlit as st
import theme


def header(title: str, purpose: str, picture: str, *styles: str, wide: bool = False,
           has_figure: bool = False):
    """Picture, page title and one sentence saying what the page helps you do.

    Returns the place for the page's main figure (see `figure`). `wide`: a long title.
    `has_figure`: the page fills that place.
    """
    theme.page("frame", *styles)
    with st.container(key="headbox"):
        st.html(f'<div class="draw t">{theme.pictures(picture)}</div>')
        with st.container(key="head_text"):
            st.html(f'<div class="{"wide" if wide else "short"}"><h1>{title}</h1>'
                    f'<p class="lead">{purpose}</p></div>')
            place = st.empty()
            if has_figure:  # its space is kept, so the picture below it on a phone never moves
                place.html('<div style="visibility: hidden" aria-hidden="true"><div class="bigl">'
                           '&nbsp;</div><div class="bign">&nbsp;</div><div class="chg">&nbsp;'
                           "</div></div>")
            return place


def figure(place, label: str, value: str, change: str = "") -> None:
    """The one big number at the top of the page."""
    place.html(f'<div><div class="bigl">{label}</div><div class="bign">{value}</div>'
               f'<div class="chg">{change}</div></div>')


def side_by_side():
    """Two places: controls that stay in view, and the results."""
    with st.container(key="body"):
        left, right = st.columns([1, 4])
    return left.container(key="rail"), right.container(key="board")


def filters(place, label: str):
    """The page's controls: always open on a laptop, a list that opens on a phone.

    It must really be open on a laptop. Streamlit switches off everything inside a closed list
    (`inert`), so styling alone would show controls that ignore every click.
    """
    return place.container(key="filters").expander(label, expanded=not theme.is_phone())


def side_note(place, *texts: str) -> None:
    with place.container(key="rail_note"):
        for text in texts:
            st.caption(text)


def links(place, items: list[tuple[str, str]]) -> None:
    """Links to headings (`id`) further down the page."""
    place.html('<nav class="links" aria-label="On this page">'
               + "".join(f'<a href="#{i}">{text}</a>' for i, text in items) + "</nav>")


def full():
    return st.container(key="full")


def cell(key: str, place=st):
    return place.container(key=f"sec_{key}")


@contextmanager
def pair(key: str, widths=2):
    """Cells next to each other on a laptop and below each other on a phone."""
    with st.container(key=f"pair_{key}"):
        yield st.columns(widths)


def chart_place(key: str, height: int):
    """A place that already has the height of its chart, so nothing moves when it is drawn."""
    place = st.container(key=f"place_{key}")
    place.html(f"<style>.st-key-place_{key} {{min-height: {height}px; gap: 0;}}</style>")
    return place


def facts(items: list[tuple[str, str, str]]) -> None:
    """Figures in one row: (label, value, what it means)."""
    st.markdown('<div class="facts">' + "".join(
        f"<div><span>{label}</span><b>{value}</b><i>{sub}</i></div>"
        for label, value, sub in items) + "</div>", unsafe_allow_html=True)


def note(text: str, kind: str = "insight") -> None:
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def explain(text: str) -> None:
    st.markdown(f'<div class="explain">{text}</div>', unsafe_allow_html=True)


def takeaway(text: str) -> None:
    """The one thing to remember from the chart that follows."""
    st.markdown(f'<div class="takeaway">{text}</div>', unsafe_allow_html=True)


def more(text: str, label: str = "More about this chart") -> None:
    with st.expander(label):
        explain(text)


def show(fig: go.Figure, height: int = 420, legend: bool = False, key: str | None = None) -> None:
    theme.show(fig, height, legend=legend, key=key)


def money(v: float) -> str:
    return f"${v:,.0f}"
