"""Data behind the front page: town prices, price counts and the simplified map."""

import pandas as pd
import pytest

from hdb import config, summaries, town_map


@pytest.fixture(scope="module")
def sales():
    return summaries.load(summaries.AFFORDABILITY)


def test_simplify_keeps_ends_and_corners():
    line = [[0, 0], [1, 0.00001], [2, 0], [2, 1], [2, 2]]
    assert town_map.simplify(line) == [[0, 0], [2, 0], [2, 2]]
    ring = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    assert town_map.simplify(ring) == ring


def test_town_prices_are_the_published_medians_in_order(sales):
    prices = town_map.town_prices(sales, "4 ROOM")
    assert prices["median_price"].is_monotonic_decreasing
    for r in prices.itertuples():
        group = sales[(sales["town"] == r.town) & (sales["flat_type"] == "4 ROOM")]
        assert group["median_price"].iloc[0] == r.median_price
        assert group["sales"].sum() == r.sales


def test_price_counts_lose_no_sale_and_leave_no_gap(sales):
    counts = town_map.price_counts(sales, "TAMPINES", "4 ROOM")
    group = sales[(sales["town"] == "TAMPINES") & (sales["flat_type"] == "4 ROOM")]
    assert counts["sales"].sum() == group["sales"].sum()
    assert set(counts["up_to"].diff().dropna()) == {25_000}
    assert town_map.price_counts(sales, "TAMPINES", "NO SUCH TYPE").empty


def test_price_at_the_edge_of_a_step_stays_in_that_step():
    d = pd.DataFrame({"town": "A", "flat_type": "B", "price_band": [500_000, 505_000],
                      "sales": [2, 1]})
    counts = town_map.price_counts(d, "A", "B")
    assert dict(zip(counts["up_to"], counts["sales"], strict=True)) == {500_000: 2, 525_000: 1}


@pytest.mark.skipif(not (config.PROCESSED_DIR / "planning_areas.geojson").exists(),
                    reason="map file not built")
def test_every_town_is_on_the_map_with_one_label(sales):
    areas = town_map.load_areas(config.PROCESSED_DIR / "planning_areas.geojson")
    names = {f["properties"]["name"] for f in areas["features"]}
    rows = town_map.area_rows(town_map.town_prices(sales, "4 ROOM"))
    assert {r["name"] for r in rows} <= names
    labels = [r["town"] for r in rows if r["labelled"]]
    assert len(labels) == len(set(labels)) == 26
