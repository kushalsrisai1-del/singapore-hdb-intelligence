"""The small summary files must give exactly the same answers as the full sales table."""

import numpy as np
import pandas as pd
import pytest

from hdb import config, eda, summaries
from hdb import summaries as S
from hdb.validate import ValidationError


@pytest.fixture(scope="module")
def sales():
    return eda.load_resale()


@pytest.fixture(scope="module")
def complete(sales):
    return sales[~sales["is_partial_month"]]


# ---------------------------------------------------------------- committed files vs full data

@pytest.mark.parametrize("name", list(S.FILES))
def test_committed_file_is_what_the_sales_data_gives(sales, name):
    """Fails if the sales data changes without rebuilding the summaries."""
    fresh = S.build_all(sales)[name]
    pd.testing.assert_frame_equal(S.load(name), fresh, check_dtype=False, rtol=1e-6)


def test_no_summary_includes_the_partial_month(sales):
    last = sales.loc[~sales["is_partial_month"], "month"].max()
    assert sales["month"].max() > last  # the data does have a partial month to leave out
    assert S.load(S.MONTHLY)["month"].max() == last
    assert S.load(S.MILLION)["month"].max() == last


@pytest.mark.parametrize("budget", [200_000, 455_000, 600_000, 1_000_000, 2_000_000])
def test_any_budget_matches_a_direct_count(complete, budget):
    end = complete["month"].max()
    recent = complete[complete["month"] > end - pd.DateOffset(months=12)]
    assert recent["month"].nunique() == 12
    want = recent.assign(inside=recent["resale_price"] <= budget).groupby(
        ["town", "flat_type"], observed=True).agg(
        sales=("inside", "size"), sales_within=("inside", "sum"),
        median_price=("resale_price", "median"))
    got = S.within_budget(S.load(S.AFFORDABILITY), budget).set_index(["town", "flat_type"])
    assert len(got) == len(want)
    for key, row in want.iterrows():
        assert got.loc[key, "sales"] == row["sales"], key
        assert got.loc[key, "sales_within"] == row["sales_within"], key
        assert got.loc[key, "median_price"] == pytest.approx(row["median_price"]), key


def test_million_counts_match_a_direct_count(complete):
    data = S.load(S.MILLION)
    big = complete[complete["resale_price"] >= 1_000_000]
    by_year = S.million_by_year(data).set_index("year")
    assert by_year["million_sales"].sum() == len(big)
    assert (complete.loc[complete["year"] < by_year.index.min(), "resale_price"] < 1e6).all()
    for year in by_year.index:
        rows = complete[complete["year"] == year]
        assert by_year.loc[year, "million_sales"] == (big["year"] == year).sum()
        assert by_year.loc[year, "total_sales"] == len(rows)
        assert by_year.loc[year, "is_complete"] == (rows["month"].nunique() == 12)
    town = S.million_by_town(data, 2025).set_index("town")["million_sales"]
    want = big[big["year"] == 2025]["town"].astype(str).value_counts()
    assert town[town > 0].to_dict() == want.to_dict()


def test_monthly_figures_match_a_direct_calculation(complete):
    monthly = S.load(S.MONTHLY)
    modern = complete[complete["year"] >= 2017]
    total = monthly[monthly["flat_type"] == S.ALL].set_index("month")
    want = modern.groupby("month")["resale_price"].agg(["size", "median"])
    assert total["sales"].to_dict() == want["size"].to_dict()
    np.testing.assert_allclose(total["median_price"], want["median"])
    row = monthly[(monthly["month"] == "2026-11-01") & (monthly["flat_type"] == "4 ROOM")]
    direct = modern[(modern["month"] == "2026-11-01") & (modern["flat_type"] == "4 ROOM")]
    assert row["median_price"].item() == direct["resale_price"].median()


def test_lease_result_matches_an_independent_regression(complete):
    """Same model fitted another way: explicit dummy columns, no within-group subtraction."""
    d = complete[(complete["year"] == 2025) & complete["town"].isin(["TOA PAYOH", "PUNGGOL",
                                                                     "QUEENSTOWN"])]
    got = S.lease_differences(d).set_index("lease_band")["difference_pct"]
    band = pd.cut(d["remaining_lease_years"].astype(float), S.LEASE_EDGES,
                  labels=S.LEASE_BANDS, right=False).astype(str)
    use = band.isin(got.dropna().index).to_numpy()
    d, band = d[use], band[use]
    group = (d["town"].astype(str) + d["flat_type"].astype(str)
             + d["month"].dt.to_period("Q").astype(str))
    x = pd.concat([pd.get_dummies(band).drop(columns=S.LEASE_REFERENCE), pd.get_dummies(group)],
                  axis=1).astype(float)
    x["floor"] = d["storey_mid"].astype(float)
    x["log_area"] = np.log(d["floor_area_sqm"].astype(float))
    y = np.log(d["price_per_sqm"].astype(float))
    coef = pd.Series(np.linalg.lstsq(x.to_numpy(), y.to_numpy(), rcond=None)[0], index=x.columns)
    bands = [b for b in got.dropna().index if b != S.LEASE_REFERENCE]
    assert len(bands) >= 4
    np.testing.assert_allclose(got[bands], (np.exp(coef[bands]) - 1) * 100, atol=1e-3)


# ---------------------------------------------------------------- made-up data with known answers

def test_lease_method_recovers_a_known_effect_despite_location_and_market():
    """Old flats sit in the dear town and prices rise over time; the true gap is exactly -20%."""
    rng = np.random.default_rng(0)
    rows = []
    for town, base, old_share in (("DEAR", 9000, 0.8), ("CHEAP", 4000, 0.2)):
        for i, month in enumerate(pd.date_range("2024-01-01", periods=12, freq="MS")):
            for _ in range(40):
                old = rng.random() < old_share
                floor, area = rng.integers(1, 30), rng.uniform(80, 110)
                psm = base * 1.03 ** (i // 3) * (0.8 if old else 1) * np.exp(
                    0.01 * floor - 0.2 * np.log(area / 90))
                rows.append((month, 2024, town, "4 ROOM", psm * area, psm, area, float(floor),
                             52.0 if old else 95.0, False))
    df = pd.DataFrame(rows, columns=["month", "year", "town", "flat_type", "resale_price",
                                     "price_per_sqm", "floor_area_sqm", "storey_mid",
                                     "remaining_lease_years", "is_partial_month"])
    got = S.lease_differences(df).set_index("lease_band")["difference_pct"]
    assert got["50–54"] == pytest.approx(-20, abs=1e-3)
    assert got["90+"] == 0 and got.drop(["50–54", "90+"]).isna().all()  # no sales: left empty


def _monthly(rows):
    out = pd.DataFrame(rows, columns=["month", "flat_type", "sales", "median_price"])
    return out.assign(month=pd.to_datetime(out["month"]))


def test_monthly_sentences_follow_the_rules():
    text = S.monthly_sentences(_monthly([
        ("2025-11-01", S.ALL, 1000, 500_000), ("2025-11-01", "3 ROOM", 500, 400_000),
        ("2025-11-01", "4 ROOM", 500, 600_000),
        ("2026-10-01", S.ALL, 2000, 550_000),
        ("2026-11-01", S.ALL, 1500, 551_000), ("2026-11-01", "3 ROOM", 100, 396_000),
        ("2026-11-01", "4 ROOM", 1400, 612_000)]))
    assert text[0] == ("**1,500 flats** were resold in November 2026: 25.0% fewer than "
                       "October 2026 and 50.0% more than November 2025.")
    assert "about the same as October 2026 and 10.2% higher than November 2025" in text[1]
    assert "4-room up 2.0%, 3-room down 1.0%" in text[2]
    assert "different kinds of flats" in text[3]  # +10.2% overall, no type over 2%


def test_monthly_sentences_do_not_claim_a_mix_change_or_missing_comparisons():
    text = S.monthly_sentences(_monthly([
        ("2025-11-01", S.ALL, 1000, 500_000), ("2025-11-01", "3 ROOM", 500, 400_000),
        ("2025-11-01", "4 ROOM", 500, 600_000),
        ("2026-11-01", S.ALL, 1000, 510_000), ("2026-11-01", "3 ROOM", 500, 400_000),
        ("2026-11-01", "4 ROOM", 500, 630_000)]))
    assert len(text) == 3 and "October" not in " ".join(text)
    assert S.monthly_sentences(_monthly([])) == []


def test_budget_must_be_a_step():
    with pytest.raises(ValueError, match="multiple"):
        S.within_budget(S.load(S.AFFORDABILITY), 501_000)


@pytest.mark.parametrize("name, column", [
    (S.AFFORDABILITY, "sales"), (S.MILLION, "million_sales"), (S.MONTHLY, "sales"),
    (S.LEASE, "sales")])
def test_a_wrong_total_is_rejected(sales, name, column):
    tables = {n: S.load(n) for n in S.FILES}
    S.check(tables, sales)  # the real files pass
    wrong = tables[name].copy()
    wrong.loc[wrong[column].idxmax(), column] += 1
    with pytest.raises(ValidationError, match="do not match"):
        S.check({**tables, name: wrong}, sales)


def test_an_included_partial_month_is_rejected(sales):
    tables = {n: S.load(n) for n in S.FILES}
    extra = tables[S.MILLION].iloc[[0]].assign(month=sales["month"].max(), million_sales=0)
    with pytest.raises(ValidationError, match="partial month"):
        S.check({**tables, S.MILLION: pd.concat([tables[S.MILLION], extra])}, sales)


def test_summary_files_stay_small():
    assert set(S.FILES) == {S.AFFORDABILITY, S.LEASE, S.MILLION, S.MONTHLY, S.YEARLY, S.RECENT,
                            S.FORM}
    for name, f in summaries.FILES.items():
        limit = 300_000 if name == S.RECENT else 100_000
        assert (config.PROCESSED_DIR / f).stat().st_size < limit, f


def test_yearly_file_gives_the_same_trend_as_the_full_table(complete):
    yearly = S.load(S.YEARLY)
    for town, flat_type in (("TAMPINES", "4 ROOM"), ("BUKIT TIMAH", "EXECUTIVE")):
        got = yearly[(yearly["town"] == town) & (yearly["flat_type"] == flat_type)]
        want = eda.price_trend(complete[(complete["town"] == town)
                                        & (complete["flat_type"] == flat_type)], "Y")
        want = want[want["transactions"] > 0]
        assert got["year"].astype(str).tolist() == want["period"].astype(str).tolist()
        assert got["transactions"].tolist() == want["transactions"].tolist()
        np.testing.assert_allclose(got["median_price"], want["median_price"])


def test_form_choices_are_the_same_as_from_the_full_table(sales):
    from hdb import estimator as ES
    from hdb import features, selection
    _model, meta = selection.load_selected()
    want = ES.form_options(features.prepare_model_data(sales, eda.load_price_index()), meta)
    got = ES.form_options_from_summary(S.load(S.FORM), want.latest_month, meta)
    assert got.towns == want.towns and got.flat_types == want.flat_types
    assert got.models_by_type == want.models_by_type
    assert got.storey_ranges == want.storey_ranges and got.lease_median == want.lease_median
    pd.testing.assert_frame_equal(got.area_stats, want.area_stats, check_dtype=False,
                                  check_names=False)


@pytest.mark.parametrize("town, flat_type, size", [
    ("TAMPINES", "4 ROOM", 93.0), ("BISHAN", "5 ROOM", 120.0), ("BUKIT MERAH", "1 ROOM", 31.0)])
def test_similar_sales_are_the_same_as_from_the_full_table(sales, town, flat_type, size):
    from hdb import estimator as ES
    from hdb import features
    from hdb.predict import FlatDetails
    flat = FlatDetails(town, flat_type, "MODEL A", size, 7, 9, 1998, pd.Timestamp("2026-12-01"))
    data = features.prepare_model_data(sales, eda.load_price_index())
    want, got = ES.comparable_sales(data, flat), ES.comparable_sales(S.load(S.RECENT), flat)
    assert len(got) == len(want) > 0
    text = ["block", "street_name", "storey_range", "flat_model"]
    pd.testing.assert_frame_equal(got.astype({c: str for c in text}),
                                  want.astype({c: str for c in text}), check_dtype=False)
