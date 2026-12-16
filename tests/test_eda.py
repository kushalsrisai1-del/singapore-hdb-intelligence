"""Tests for EDA functions on small hand-made data with known answers."""

import numpy as np
import pandas as pd
import pytest

from hdb import eda


def make_df(rows):
    cols = ["month", "town", "flat_type", "resale_price", "floor_area_sqm", "storey_range",
            "storey_mid", "remaining_lease_years", "is_partial_month"]
    df = pd.DataFrame(rows, columns=cols)
    df["month"] = pd.to_datetime(df["month"])
    df["year"] = df["month"].dt.year
    df["price_per_sqm"] = df["resale_price"] / df["floor_area_sqm"]
    df["lease_commence_year"] = 2000
    df["date_basis"] = np.where(df["month"] < eda.DATE_BASIS_CHANGE, "approval",
                                "registration")
    return df


@pytest.fixture
def df():
    rows = []
    for m in range(1, 13):  # 2024: full year, constant prices
        rows.append([f"2024-{m:02d}-01", "A", "4 ROOM", 500_000, 100, "04 TO 06", 5, 80, False])
        rows.append([f"2024-{m:02d}-01", "B", "4 ROOM", 400_000, 100, "01 TO 03", 2, 60, False])
    for m in range(1, 13):  # 2025: Dec is partial
        rows.append([f"2025-{m:02d}-01", "A", "4 ROOM", 550_000, 100, "10 TO 12", 11, 90,
                     m == 12])
        rows.append([f"2025-{m:02d}-01", "B", "3 ROOM", 300_000, 70, "01 TO 03", 2, 50,
                     m == 12])
    return make_df(rows)


def test_price_trend_excludes_partial_and_marks_incomplete(df):
    t = eda.price_trend(df, "Y").set_index("period")
    assert t.loc["2024", "is_complete"]
    assert not t.loc["2025", "is_complete"]  # December excluded -> 11 months
    assert t.loc["2025", "months_covered"] == 11
    assert t.loc["2025", "transactions"] == 22
    assert t.loc["2024", "median_price"] == 450_000


def test_price_trend_quarterly_flags_incomplete_quarter(df):
    t = eda.price_trend(df, "Q").set_index("period")
    assert t.loc["2025Q3", "is_complete"]
    assert not t.loc["2025Q4", "is_complete"]


def test_complete_years_and_latest(df):
    assert eda.complete_years(df) == [2024]  # 2025 lacks December (partial)
    assert eda.latest_complete_year(df) == 2024
    assert eda.latest_complete_year(df[df["year"] == 2025]) is None


@pytest.mark.parametrize("text, expected", [
    ("01 TO 03", "1–3"), ("49 TO 51", "49–51"), ("odd", "odd")])
def test_storey_label(text, expected):
    assert eda.storey_label(text) == expected


def test_price_trend_bad_freq(df):
    with pytest.raises(ValueError):
        eda.price_trend(df, "W")


def test_add_yoy(df):
    t = eda.add_yoy(eda.price_trend(eda.filter_data(df, towns=["A"]), "Y"))
    assert t["median_price_change_pct"].iloc[1] == pytest.approx(10.0)


def test_filter_data(df):
    out = eda.filter_data(df, years=(2025, 2025), towns=["B"], flat_types=["3 ROOM"])
    assert len(out) == 12
    assert len(eda.filter_data(df)) == len(df)


def test_group_summary_flags_small_groups(df):
    s = eda.group_summary(df, "town").set_index("town")
    assert s.loc["A", "transactions"] == 23
    assert s["low_sample"].all()  # fewer than 30 rows each


def test_relative_psm_is_one_for_identical_flats(df):
    rel = eda.add_relative_psm(df)
    assert np.allclose(rel["relative_psm"], 1.0)


def test_premium_by_detects_higher_price_on_higher_floor():
    rows = [["2024-01-01", "A", "4 ROOM", 500_000, 100, "01 TO 03", 2, 80, False],
            ["2024-01-01", "A", "4 ROOM", 550_000, 100, "10 TO 12", 11, 80, False],
            ["2024-01-01", "A", "4 ROOM", 600_000, 100, "10 TO 12", 11, 80, False]]
    p = eda.premium_by(make_df(rows), "storey_range").set_index("storey_range")
    # median psm of the group is 5,500: low floor is -9.1%, high floor median is +4.5%
    assert p.loc["01 TO 03", "premium_pct"] == pytest.approx(-9.09, abs=0.01)
    assert p.loc["10 TO 12", "premium_pct"] == pytest.approx(4.545, abs=0.01)


def test_lease_band_edges():
    d = pd.DataFrame({"remaining_lease_years": [49.9, 50, 89.99, 90, 99]})
    assert eda.add_lease_band(d)["lease_band"].astype(str).tolist() == [
        "<50", "50-60", "80-90", "90+", "90+"]


def test_town_growth(df):
    g = eda.town_growth(df, 2024, 2025).set_index("town")
    assert g.loc["A", "change_pct"] == pytest.approx(10.0)
    assert g.loc["B", "change_pct"] == pytest.approx((300_000 / 70) / 4000 * 100 - 100)


def test_flat_type_mix_rows_sum_to_one(df):
    mix = eda.flat_type_mix(df)
    assert np.allclose(mix.sum(axis=1), 1.0)


def test_robust_outliers_flags_extreme_price():
    rows = [["2024-01-01", "A", "4 ROOM", 500_000 + i * 1000, 100, "01 TO 03", 2, 80, False]
            for i in range(50)]
    rows.append(["2024-01-01", "A", "4 ROOM", 5_000_000, 100, "01 TO 03", 2, 80, False])
    out = eda.robust_outliers(make_df(rows), threshold=5)
    assert out["resale_price"].tolist() == [5_000_000]


def test_lease_inconsistencies():
    d = pd.DataFrame({"remaining_lease_source": ["official", "official", "estimated"],
                      "remaining_lease_years": [60.0, 40.0, 50.0],
                      "remaining_lease_estimate_years": [60.2, 55.0, 80.0]})
    assert eda.lease_inconsistencies(d).index.tolist() == [1]


def test_planning_area_values_expands_multi_area_towns():
    t = pd.DataFrame({"town": ["CENTRAL AREA", "BEDOK"], "median_psm": [9000, 6000],
                      "transactions": [10, 20]})
    out = eda.planning_area_values(t, "median_psm")
    assert set(out["planning_area"]) == {"OUTRAM", "ROCHOR", "DOWNTOWN CORE", "BEDOK"}
    assert (out.loc[out["town"] == "CENTRAL AREA", "median_psm"] == 9000).all()


def test_quarterly_vs_index_rebases_to_100(df):
    rpi = pd.DataFrame({"year": [2024] * 4 + [2025] * 4, "quarter": [1, 2, 3, 4] * 2,
                        "rpi": [100, 101, 102, 103, 104, 105, 106, 107]})
    q = eda.quarterly_vs_index(df, rpi, start_year=2024)
    assert q["psm_rebased"].iloc[0] == pytest.approx(100)
    assert q["rpi_rebased"].iloc[0] == pytest.approx(100)
    assert q["rpi_rebased"].iloc[-1] == pytest.approx(107)
