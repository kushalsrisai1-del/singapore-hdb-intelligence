"""Chart data for the Interactive Explorer page (Apache ECharts).

Plain functions with no Streamlit or ECharts imports, so they are easy to test. They reuse the
EDA helpers (`eda.price_trend`, `eda.group_summary`, ...), which already leave out the partial
month, exactly like the Market dashboard.

Option builders return ECharts option dictionaries. JavaScript formatters (for "$" labels and
tooltips) are passed in by the page; when they are omitted the option is plain JSON.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from hdb import eda

TEAL = "#0f766e"
TEAL_LIGHT = "#99f6e4"
SLATE = "#64748b"
ALL_TYPES = "All flat types"
FLAT_TYPE_ORDER = ["1 ROOM", "2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE",
                   "MULTI-GENERATION"]
# Same colours per flat type as the Market dashboard.
FLAT_COLORS = dict(zip(FLAT_TYPE_ORDER, ["#cbd5e1", "#94a3b8", "#5eead4", "#0f766e",
                                         "#134e4a", "#b45309", "#78350f"], strict=True))
HEAT_COLORS = ["#f0fdfa", "#99f6e4", "#2dd4bf", "#0f766e", "#134e4a"]


def _int_or_none(v: Any) -> int | None:
    return None if pd.isna(v) else int(round(float(v)))


def year_options(df: pd.DataFrame) -> tuple[list[int], int, set[int]]:
    """All years, the default (latest complete year) and the set of complete years.

    Same rule as the Market dashboard's year picker.
    """
    years = sorted(int(y) for y in df["year"].unique())
    complete = set(eda.complete_years(df))
    default = max(complete) if complete else years[-1]
    return years, default, complete


def flat_types_in(df: pd.DataFrame) -> list[str]:
    present = {str(t) for t in df["flat_type"].unique()}
    return [t for t in FLAT_TYPE_ORDER if t in present]


# ---------------------------------------------------------------- a. price trend

def trend_data(df: pd.DataFrame, flat_types: list[str] | None = None) -> dict:
    """Monthly median resale price: one series per selected flat type, or one overall series.

    Months missing for a flat type are None, so the line shows a gap instead of a false value.
    The partial month is left out (by `eda.price_trend`).
    """
    if flat_types:
        sub = eda.filter_data(df, flat_types=flat_types)
        t = eda.price_trend(sub, "M", by="flat_type")
        periods = sorted(t["period"].unique())
        series = []
        for ft in [f for f in FLAT_TYPE_ORDER if f in flat_types]:
            vals = t[t["flat_type"].astype(str) == ft].set_index("period")["median_price"]
            series.append({"name": ft, "values": [_int_or_none(vals.get(p)) for p in periods]})
    else:
        t = eda.price_trend(df, "M")
        periods = list(t["period"])
        series = [{"name": ALL_TYPES,
                   "values": [_int_or_none(v) for v in t["median_price"]]}]
    return {"periods": [str(p) for p in periods], "series": series}


def trend_option(data: dict, axis_formatter: Any = None, tooltip_formatter: Any = None
                 ) -> dict:
    """Line chart with a zoom slider under it (drag its handles, or drag the selected window)."""
    single = len(data["series"]) == 1
    series = []
    for s in data["series"]:
        color = TEAL if s["name"] == ALL_TYPES else FLAT_COLORS.get(s["name"], SLATE)
        series.append({
            "name": s["name"], "type": "line", "data": s["values"], "showSymbol": False,
            "connectNulls": False, "lineStyle": {"width": 2, "color": color},
            "itemStyle": {"color": color},
            **({"areaStyle": {"color": color, "opacity": 0.08}} if single else {}),
        })
    y_axis: dict = {"type": "value", "name": "Median price (SGD)", "nameGap": 14,
                    "splitLine": {"lineStyle": {"color": "#e2e8f0"}}}
    if axis_formatter is not None:
        y_axis["axisLabel"] = {"formatter": axis_formatter}
    tooltip: dict = {"trigger": "axis"}
    if tooltip_formatter is not None:
        tooltip["valueFormatter"] = tooltip_formatter
    return {
        "animation": False,
        "color": [s["lineStyle"]["color"] for s in series],
        "tooltip": tooltip,
        "legend": {"show": not single, "top": 0},
        "grid": {"left": 70, "right": 24, "top": 40, "bottom": 80},
        "xAxis": {"type": "category", "data": data["periods"], "boundaryGap": False},
        "yAxis": y_axis,
        "dataZoom": [
            {"type": "slider", "start": 0, "end": 100, "height": 24, "bottom": 18,
             "fillerColor": "rgba(15,118,110,0.15)", "borderColor": "#cbd5e1",
             "handleStyle": {"color": TEAL}},
        ],  # slider only: an in-chart ("inside") zoom would capture the page's mouse wheel
        "series": series,
    }


# ---------------------------------------------------------------- b. heatmap

def heatmap_data(df: pd.DataFrame, year: int) -> dict:
    """Median price per sqm for every town x flat type in one year.

    Towns are ordered from most to least expensive (overall median price per sqm), so the
    most expensive town is at the top. Each cell is
    [flat-type index, town index, median price per sqm, sales, low_sample].
    """
    snap = eda.filter_data(df, years=(year, year))
    if snap.empty:
        return {"towns": [], "flat_types": [], "cells": [], "min": 0, "max": 0,
                "scale_min": 0, "scale_max": 0}
    by_town = eda.group_summary(snap, "town")  # sorted high -> low
    towns = [str(t) for t in by_town["town"]][::-1]  # ECharts draws the first row at bottom
    types = flat_types_in(snap)
    g = eda.group_summary(snap, ["town", "flat_type"])
    t_idx = {t: i for i, t in enumerate(towns)}
    f_idx = {f: i for i, f in enumerate(types)}
    cells = [[f_idx[str(r.flat_type)], t_idx[str(r.town)], int(round(r.median_psm)),
              int(r.transactions), bool(r.low_sample)]
             for r in g.itertuples(index=False)]
    vals = pd.Series([c[2] for c in cells], dtype=float)
    # The colour scale covers the middle 90% of cells (rounded to $100), so a few extreme
    # cells (e.g. Central Area) do not wash out every other colour. They show at the darkest
    # (or lightest) shade; exact values stay in the tooltip.
    lo = int(vals.quantile(0.05) // 100 * 100)
    hi = int(-(-vals.quantile(0.95) // 100) * 100)
    return {"towns": towns, "flat_types": types, "cells": cells,
            "min": int(vals.min()), "max": int(vals.max()),
            "scale_min": lo, "scale_max": max(hi, lo + 100)}


def heatmap_option(data: dict, tooltip_formatter: Any = None) -> dict:
    tooltip: dict = {"position": "top"}
    if tooltip_formatter is not None:
        tooltip["formatter"] = tooltip_formatter
    return {
        "animation": False,
        "tooltip": tooltip,
        "grid": {"left": 150, "right": 30, "top": 10, "bottom": 90},
        "xAxis": {"type": "category", "data": data["flat_types"], "splitArea": {"show": True},
                  "axisLabel": {"interval": 0, "rotate": 30}},
        "yAxis": {"type": "category", "data": data["towns"], "splitArea": {"show": True},
                  "axisLabel": {"interval": 0}},
        # dimension 2 = price per sqm (by default ECharts would colour by the LAST value of
        # each cell, which is the low-sample flag)
        "visualMap": {"dimension": 2, "min": data["scale_min"], "max": data["scale_max"],
                      "calculable": True,
                      "orient": "horizontal", "left": "center", "bottom": 0,
                      "text": ["Higher $/sqm", "Lower"], "precision": 0,
                      "inRange": {"color": HEAT_COLORS}},
        "series": [{"name": "Median price per sqm", "type": "heatmap", "data": data["cells"],
                    "encode": {"x": 0, "y": 1, "value": 2},
                    "itemStyle": {"borderColor": "#ffffff", "borderWidth": 1},
                    "emphasis": {"itemStyle": {"borderColor": "#0f172a", "borderWidth": 1}}}],
    }


# ---------------------------------------------------------------- c. town ranking

def ranking_data(df: pd.DataFrame, year: int, flat_type: str | None = None) -> dict:
    """Towns ranked by median price per sqm in one year (optionally within one flat type).

    Sorted low -> high, because ECharts draws the first bar at the bottom: the most expensive
    town ends up at the top.
    """
    snap = eda.filter_data(df, years=(year, year),
                           flat_types=[flat_type] if flat_type and flat_type != ALL_TYPES
                           else None)
    if snap.empty:
        return {"towns": [], "values": [], "transactions": [], "low_sample": []}
    g = eda.group_summary(snap, "town").sort_values("median_psm").reset_index(drop=True)
    return {"towns": [str(t) for t in g["town"]],
            "values": [int(round(v)) for v in g["median_psm"]],
            "transactions": [int(n) for n in g["transactions"]],
            "low_sample": [bool(b) for b in g["low_sample"]]}


def ranking_option(data: dict, axis_formatter: Any = None, label_formatter: Any = None
                   ) -> dict:
    """Horizontal bars. Towns with few sales (less reliable median) are drawn lighter."""
    bars = [{"value": v, "sales": n,
             "itemStyle": {"color": TEAL_LIGHT if low else TEAL}}
            for v, n, low in zip(data["values"], data["transactions"], data["low_sample"],
                                 strict=True)]
    x_axis: dict = {"type": "value", "name": "Median price per sqm (SGD)",
                    "nameLocation": "middle", "nameGap": 28,
                    "splitLine": {"lineStyle": {"color": "#e2e8f0"}}}
    if axis_formatter is not None:
        x_axis["axisLabel"] = {"formatter": axis_formatter}
    label: dict = {"show": True, "position": "right", "color": "#334155", "fontSize": 11}
    if label_formatter is not None:
        label["formatter"] = label_formatter
    return {
        "animation": False,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 150, "right": 70, "top": 10, "bottom": 50},
        "xAxis": x_axis,
        "yAxis": {"type": "category", "data": data["towns"], "axisLabel": {"interval": 0}},
        "series": [{"name": "Median price per sqm", "type": "bar", "data": bars,
                    "barMaxWidth": 18, "label": label}],
    }
