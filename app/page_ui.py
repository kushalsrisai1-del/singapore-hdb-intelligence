"""Look and small helpers shared by the light pages (affordability, lease, million-dollar)."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

TEAL, LIGHT_TEAL, SLATE = "#0f766e", "#99f6e4", "#64748b"

_CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px;}
h1 {font-size: 1.9rem !important; font-weight: 700 !important; margin-bottom: 0 !important;}
h3 {font-size: 1.15rem !important; font-weight: 650 !important; margin-top: 1.2rem !important;}
.subtitle {color: #475569; font-size: 0.95rem; margin: 0.2rem 0 0.9rem 0;}
.badge {display: inline-block; background: #ccfbf1; color: #115e59; font-size: 0.72rem;
        font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-left: 8px;
        vertical-align: middle;}
.kpi {background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px;
      margin-bottom: 8px;}
.kpi .label {font-size: 0.72rem; color: #64748b; text-transform: uppercase;
             letter-spacing: 0.05em; font-weight: 600;}
.kpi .value {font-size: 1.35rem; font-weight: 700; color: #0f172a; margin-top: 2px;}
.kpi .sub {font-size: 0.78rem; color: #64748b;}
.explain {color: #475569; font-size: 0.86rem; line-height: 1.45; margin: -0.3rem 0 0.6rem 0;}
.insight {background: #f0fdfa; border-left: 4px solid #0f766e; padding: 10px 14px;
          border-radius: 6px; margin: 6px 0 12px 0; font-size: 0.9rem; line-height: 1.5;}
.caution {background: #fffbeb; border-left: 4px solid #b45309; padding: 10px 14px;
          border-radius: 6px; margin: 6px 0 12px 0; font-size: 0.9rem; line-height: 1.5;}
</style>
"""


def header(title: str, badge: str, subtitle: str) -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown(f'<h1>{title} <span class="badge">{badge}</span></h1>', unsafe_allow_html=True)
    st.markdown(f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)


def note(text: str, kind: str = "insight") -> None:
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def explain(text: str) -> None:
    st.markdown(f'<div class="explain">{text}</div>', unsafe_allow_html=True)


def show(fig: go.Figure, height: int, title: str | None = None, key: str | None = None) -> None:
    fig.update_layout(
        template="plotly_white", height=height, showlegend=False,
        margin=dict(l=10, r=10, t=46 if title else 20, b=10),
        title=dict(text=title, x=0, font=dict(size=14, color="#334155")) if title else None,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12.5, color="#1f2937"))
    fig.update_yaxes(gridcolor="#eef2f7")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)
