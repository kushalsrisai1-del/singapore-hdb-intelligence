"""Tests for the Interactive Explorer chart-data functions (small hand-made data)."""

import json

import numpy as np
import pandas as pd
import pytest

from hdb import eda, explorer


def make_df(rows):
    cols = ["month", "town", "flat_type", "resale_price", "floor_area_sqm", "is_partial_month"]
    df = pd.DataFrame(rows, columns=cols)
    df["month"] = pd.to_datetime(df["month"])
    df["year"] = df["month"].dt.year
    df["price_per_sqm"] = df["resale_price"] / df["floor_area_sqm"]
    df["remaining_lease_years"] = 80.0
    df["date_basis"] = np.where(df["month"] < eda.DATE_BASIS_CHANGE, "approval",
                                "registration")
    return df


@pytest.fixture
def df():
    rows = []
    for m in range(1, 13):  # 2024: full year
        rows.append([f"2024-{m:02d}-01", "A", "4 ROOM", 500_000, 100, False])  # 5,000/sqm
        rows.append([f"2024-{m:02d}-01", "B", "4 ROOM", 400_000, 100, False])  # 4,000/sqm
        rows.append([f"2024-{m:02d}-01", "B", "3 ROOM", 210_000, 70, False])  # 3,000/sqm
    for m in range(1, 13):  # 2025: December is partial (still being registered)
        rows.append([f"2025-{m:02d}-01", "A", "4 ROOM", 600_000, 100, m == 12])
        if m <= 6:  # 3 ROOM only sold in the first half of 2025
            rows.append([f"2025-{m:02d}-01", "B", "3 ROOM", 280_000, 70, False])
    return make_df(rows)


def test_year_options_default_is_latest_complete_year(df):
    years, default, complete = explorer.year_options(df)
    assert years == [2024, 2025]
    assert complete == {2024}  # 2025 lacks December
    assert default == 2024


def test_trend_all_types_excludes_partial_month(df):
    data = explorer.trend_data(df)
    assert data["periods"][0] == "2024-01"
    assert data["periods"][-1] == "2025-11"  # December 2025 (partial) is left out
    assert "2025-12" not in data["periods"]
    assert [s["name"] for s in data["series"]] == [explorer.ALL_TYPES]
    assert len(data["series"][0]["values"]) == len(data["periods"])
    assert data["series"][0]["values"][0] == 400_000  # median of 500k, 400k, 210k


def test_trend_by_flat_type_has_gaps_not_false_values(df):
    data = explorer.trend_data(df, ["3 ROOM", "4 ROOM"])
    names = [s["name"] for s in data["series"]]
    assert names == ["3 ROOM", "4 ROOM"]  # standard flat-type order
    three = dict(zip(data["periods"], data["series"][0]["values"], strict=True))
    assert three["2024-01"] == 210_000
    assert three["2025-06"] == 280_000
    assert three["2025-07"] is None  # no 3-room sale that month: gap, not zero


def test_trend_option_has_zoom_slider_and_is_json(df):
    opt = explorer.trend_option(explorer.trend_data(df))
    # slider only: an "inside" zoom would capture the page's mouse wheel
    assert [z["type"] for z in opt["dataZoom"]] == ["slider"]
    json.dumps(opt)  # plain JSON when no JavaScript formatter is given


def test_heatmap_cells_and_order(df):
    data = explorer.heatmap_data(df, 2024)
    assert data["flat_types"] == ["3 ROOM", "4 ROOM"]
    assert data["towns"] == ["B", "A"]  # most expensive town (A) last = drawn at the top
    cells = {(data["flat_types"][c[0]], data["towns"][c[1]]): c for c in data["cells"]}
    assert cells[("4 ROOM", "A")][2] == 5000
    assert cells[("4 ROOM", "B")][2] == 4000
    assert cells[("3 ROOM", "B")][2:4] == [3000, 12]
    assert cells[("3 ROOM", "B")][4] is True  # 12 sales < 30: flagged as low sample
    assert ("3 ROOM", "A") not in cells  # no sales -> no cell
    assert (data["min"], data["max"]) == (3000, 5000)
    # colour scale = middle 90% of cells, rounded to $100: inside the true range
    assert (data["scale_min"], data["scale_max"]) == (3100, 4900)
    opt = explorer.heatmap_option(data)
    assert (opt["visualMap"]["min"], opt["visualMap"]["max"]) == (3100, 4900)
    assert opt["visualMap"]["dimension"] == 2  # colour by price per sqm, not the last field
    json.dumps(opt)


def test_heatmap_scale_ignores_one_extreme_cell():
    rows = [["2024-01-01", f"T{i}", "4 ROOM", 500_000 + 1_000 * i, 100, False]
            for i in range(20)]
    rows.append(["2024-01-01", "CENTRAL", "4 ROOM", 1_400_000, 100, False])  # outlier
    data = explorer.heatmap_data(make_df(rows), 2024)
    assert data["max"] == 14_000
    assert data["scale_max"] < 6_000  # one outlier does not stretch the colour scale


def test_heatmap_partial_year_uses_complete_months_only(df):
    data = explorer.heatmap_data(df, 2025)
    a4 = [c for c in data["cells"]
          if data["towns"][c[1]] == "A" and data["flat_types"][c[0]] == "4 ROOM"][0]
    assert a4[3] == 11  # December 2025 sale left out


def test_heatmap_empty_year(df):
    assert explorer.heatmap_data(df, 1999)["cells"] == []


def test_ranking_sorted_low_to_high(df):
    data = explorer.ranking_data(df, 2024)
    assert data["towns"] == ["B", "A"]  # A (highest) last = top bar
    assert data["values"] == sorted(data["values"])
    assert data["transactions"] == [24, 12]


def test_ranking_within_flat_type(df):
    data = explorer.ranking_data(df, 2024, "4 ROOM")
    assert data["towns"] == ["B", "A"]
    assert data["values"] == [4000, 5000]
    assert explorer.ranking_data(df, 2024, explorer.ALL_TYPES)["transactions"] == [24, 12]


def test_ranking_option_marks_low_sample_lighter(df):
    opt = explorer.ranking_option(explorer.ranking_data(df, 2024))
    colors = [b["itemStyle"]["color"] for b in opt["series"][0]["data"]]
    assert colors == [explorer.TEAL_LIGHT, explorer.TEAL_LIGHT]  # both towns < 30 sales
    json.dumps(opt)


def test_ranking_empty(df):
    assert explorer.ranking_data(df, 2024, "EXECUTIVE")["towns"] == []
