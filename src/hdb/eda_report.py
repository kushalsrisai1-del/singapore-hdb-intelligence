"""Generate the EDA outputs: static charts (Matplotlib) and summary tables.

Usage:
    python -m hdb.eda_report

Outputs:
    reports/figures/*.png   charts used in docs/eda_findings.md
    reports/tables/*.csv    the numbers behind each chart
    reports/eda_summary.json key figures quoted in the findings
"""

from __future__ import annotations

import json
import logging
import sys

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import pandas as pd  # noqa: E402

from hdb import config, eda  # noqa: E402
from hdb.logging_utils import setup_logging  # noqa: E402

log = logging.getLogger("hdb.eda_report")

FIG_DIR = config.REPORTS_DIR / "figures"
TABLE_DIR = config.REPORTS_DIR / "tables"

INK = "#1f2937"
MUTED = "#6b7280"
ACCENT = "#0f766e"
ACCENT_2 = "#b45309"
FLAT_TYPE_ORDER = ["1 ROOM", "2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE",
                   "MULTI-GENERATION"]


def _style() -> None:
    plt.rcParams.update({
        "figure.figsize": (10, 5.2), "figure.dpi": 110, "savefig.dpi": 140,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK, "axes.edgecolor": "#d1d5db", "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e5e7eb", "grid.linewidth": 0.8, "font.size": 10,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    })


def _save(fig, name: str, source_note: str = "") -> None:
    note = "Source: HDB resale data via data.gov.sg (Singapore Open Data Licence v1.0)."
    fig.text(0.01, 0.01, f"{note} {source_note}".strip(), fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    log.info("Saved figure %s.png", name)


def _sgd(ax, axis: str = "y") -> None:
    fmt = mtick.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def build(df: pd.DataFrame, rpi: pd.DataFrame) -> dict:
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    summary: dict = {}
    full = eda.complete_months(df)
    last_full_year = int(full.groupby("year")["month"].nunique().loc[lambda s: s == 12]
                         .index.max())
    summary["coverage"] = {
        "rows": int(len(df)), "rows_excluding_partial_months": int(len(full)),
        "first_month": str(df["month"].min().date())[:7],
        "last_month": str(df["month"].max().date())[:7],
        "partial_months": sorted({str(m)[:7] for m in df.loc[df["is_partial_month"], "month"]}),
        "last_full_year": last_full_year,
    }

    # 1. Long-run yearly trend --------------------------------------------------------
    yearly = eda.add_yoy(eda.price_trend(df, "Y"))
    yearly.to_csv(TABLE_DIR / "yearly_trend.csv", index=False)
    fig, ax = plt.subplots()
    yr = yearly["period_start"].dt.year
    ax.plot(yr, yearly["median_price"], color=ACCENT, lw=2.2, label="Median resale price")
    inc = yearly[~yearly["is_complete"]]
    ax.scatter(inc["period_start"].dt.year, inc["median_price"], color=ACCENT_2, zorder=3,
               label="Incomplete year (partial months excluded)")
    ax.axvline(2012.17, color=MUTED, ls="--", lw=1)
    ax.text(2012.4, ax.get_ylim()[1] * 0.06, "Mar 2012: approval date →\nregistration date",
            fontsize=8, color=MUTED)
    ax.set_title("HDB resale prices, 1990–2026 (median, nominal SGD)")
    _sgd(ax)
    ax.legend(loc="upper left")
    _save(fig, "01_yearly_median_price")
    summary["yearly"] = {
        int(r.period_start.year): {"median_price": float(r.median_price),
                                   "median_psm": float(r.median_psm),
                                   "transactions": int(r.transactions),
                                   "months": int(r.months_covered)}
        for r in yearly.itertuples()
    }

    # 2. 4-room only (removes flat-mix effects) ---------------------------------------
    four = eda.price_trend(eda.filter_data(df, flat_types=["4 ROOM"]), "Y")
    four.to_csv(TABLE_DIR / "yearly_trend_4room.csv", index=False)
    summary["four_room_median_by_year"] = {
        int(r.period_start.year): float(r.median_price) for r in four.itertuples()}

    # 3. Quarterly trend vs official Resale Price Index ---------------------------------
    q = eda.quarterly_vs_index(df, rpi, start_year=2009)
    q.to_csv(TABLE_DIR / "quarterly_vs_rpi.csv", index=False)
    fig, ax = plt.subplots()
    ax.plot(q["period_start"], q["psm_rebased"], color=ACCENT, lw=2,
            label="Median price per sqm (this dataset)")
    ax.plot(q["period_start"], q["rpi_rebased"], color=ACCENT_2, lw=2, ls="--",
            label="HDB Resale Price Index (official)")
    qi = q[~q["is_complete"]]
    ax.scatter(qi["period_start"], qi["psm_rebased"], color="#dc2626", zorder=3,
               label="Incomplete quarter")
    ax.set_title("Quarterly prices vs official index, rebased to 100 in 2009 Q1")
    ax.legend(loc="upper left")
    _save(fig, "02_quarterly_vs_price_index")
    rpi_y = rpi.assign(yoy=rpi["rpi"].pct_change(4) * 100).tail(8)
    summary["rpi_recent_yoy_pct"] = {
        f"{int(r.year)}-Q{int(r.quarter)}": round(float(r.yoy), 1) for r in rpi_y.itertuples()}
    recent_q = eda.price_trend(eda.filter_data(df, years=(2024, 9999)), "Q")
    recent_q.to_csv(TABLE_DIR / "quarterly_trend_recent.csv", index=False)
    summary["recent_quarters"] = {
        r.period: {"median_price": float(r.median_price), "median_psm": float(r.median_psm),
                   "transactions": int(r.transactions), "complete": bool(r.is_complete)}
        for r in recent_q.itertuples()}

    # 4. Flat type mix ------------------------------------------------------------------
    mix = eda.flat_type_mix(df)
    mix = mix[[c for c in FLAT_TYPE_ORDER if c in mix.columns]]
    mix.to_csv(TABLE_DIR / "flat_type_mix.csv")
    fig, ax = plt.subplots()
    colors = ["#cbd5e1", "#94a3b8", "#5eead4", "#0f766e", "#134e4a", "#b45309", "#78350f"]
    ax.stackplot(mix.index, mix.T.values, labels=mix.columns, colors=colors[: mix.shape[1]])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlim(mix.index.min(), mix.index.max())
    ax.set_ylim(0, 1)
    ax.set_title("Share of transactions by flat type")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    _save(fig, "03_flat_type_mix")
    summary["flat_type_mix"] = {int(y): {k: round(float(v), 3) for k, v in row.items()}
                                for y, row in mix.loc[[1990, 2000, 2010, 2017,
                                                       last_full_year]].iterrows()}

    # 5. Flat type prices (recent full year) --------------------------------------------
    recent = eda.filter_data(df, years=(last_full_year, last_full_year))
    ft = eda.group_summary(recent, "flat_type")
    ft.to_csv(TABLE_DIR / f"flat_type_summary_{last_full_year}.csv", index=False)
    summary["flat_type_summary"] = ft.set_index("flat_type")[
        ["transactions", "median_price", "median_psm", "median_floor_area"]].to_dict("index")

    # 6. Towns: price per sqm and 4-room median ------------------------------------------
    towns = eda.group_summary(recent, "town")
    four_town = eda.group_summary(eda.filter_data(recent, flat_types=["4 ROOM"]), "town")
    towns = towns.merge(
        four_town[["town", "median_price", "transactions"]].rename(
            columns={"median_price": "median_price_4room", "transactions": "transactions_4room"}),
        on="town", how="left")
    towns.to_csv(TABLE_DIR / f"town_summary_{last_full_year}.csv", index=False)
    t = towns.sort_values("median_psm")
    fig, ax = plt.subplots(figsize=(10, 7.5))
    bars = ax.barh(t["town"].astype(str), t["median_psm"], color=ACCENT)
    for b, low in zip(bars, t["low_sample"], strict=True):
        if low:
            b.set_alpha(0.4)
    ax.set_title(f"Median price per sqm by town, {last_full_year} (all flat types)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(axis="y", visible=False)
    _save(fig, "04_town_price_per_sqm", "Faded bars: fewer than 30 sales.")
    summary["towns"] = towns.set_index("town")[
        ["transactions", "median_price", "median_psm", "median_price_4room",
         "median_remaining_lease"]].to_dict("index")

    growth = eda.town_growth(df, 2017, last_full_year)
    growth.to_csv(TABLE_DIR / f"town_growth_2017_{last_full_year}.csv", index=False)
    g = growth.sort_values("change_pct")
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.barh(g["town"], g["change_pct"], color=ACCENT_2)
    ax.set_title(f"Change in median price per sqm, 2017 → {last_full_year}")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.grid(axis="y", visible=False)
    _save(fig, "05_town_growth")
    summary["town_growth"] = growth.set_index("town")["change_pct"].round(1).to_dict()

    # Relationships (2017+ only: consistent storey bands and official lease) -----------
    modern = eda.filter_data(df, years=(eda.MODEL_ERA_START, 9999))

    # 7. Storey premium ------------------------------------------------------------------
    storey = eda.premium_by(modern, "storey_range")
    storey.to_csv(TABLE_DIR / "storey_premium_2017on.csv", index=False)
    s = storey[~storey["low_sample"]]
    fig, ax = plt.subplots()
    ax.bar(s["storey_range"].astype(str), s["premium_pct"], color=ACCENT)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title("Price per sqm vs storey, compared with similar flats (2017 onwards)")
    ax.set_ylabel("% above/below median for same town, flat type and year")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _save(fig, "06_storey_premium")
    summary["storey_premium_pct"] = storey.set_index("storey_range")["premium_pct"].round(
        1).to_dict()

    # 8. Lease: raw vs like-for-like (confounding example) ------------------------------
    lease = eda.premium_by(eda.add_lease_band(modern), "lease_band")
    lease.to_csv(TABLE_DIR / "lease_premium_2017on.csv", index=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    a1.bar(lease["lease_band"].astype(str), lease["median_psm"], color=MUTED)
    a1.set_title("Raw: median price per sqm")
    a1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    a2.bar(lease["lease_band"].astype(str), lease["premium_pct"], color=ACCENT)
    a2.axhline(0, color=INK, lw=0.8)
    a2.set_title("Like-for-like: vs same town, flat type, year")
    a2.yaxis.set_major_formatter(mtick.PercentFormatter())
    for a in (a1, a2):
        a.set_xlabel("Remaining lease (years)")
    fig.suptitle("Remaining lease and price (2017 onwards)", x=0.01, ha="left",
                 fontweight="bold")
    _save(fig, "07_lease_raw_vs_adjusted")
    summary["lease"] = lease.set_index("lease_band")[
        ["transactions", "median_psm", "premium_pct"]].round(1).to_dict("index")

    # 9. Floor area vs price by flat type ------------------------------------------------
    sample = modern[modern["flat_type"].isin(["3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE"])]
    sample = sample.sample(min(len(sample), 20000), random_state=42)
    fig, ax = plt.subplots()
    for ftype, color in zip(["3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE"],
                            ["#5eead4", "#0f766e", "#134e4a", "#b45309"], strict=True):
        p = sample[sample["flat_type"] == ftype]
        ax.scatter(p["floor_area_sqm"], p["resale_price"], s=4, alpha=0.25, color=color,
                   label=ftype, rasterized=True)
    ax.set_xlabel("Floor area (sqm)")
    _sgd(ax)
    ax.set_title("Floor area vs resale price, 2017 onwards (random sample of 20,000)")
    ax.legend(markerscale=4)
    _save(fig, "08_floor_area_vs_price")

    # 10. Correlations -----------------------------------------------------------------
    cols = ["resale_price", "price_per_sqm", "floor_area_sqm", "storey_mid",
            "remaining_lease_years", "lease_commence_year", "year"]
    corr = eda.correlations(modern, cols)
    corr.to_csv(TABLE_DIR / "correlations_spearman_2017on.csv")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(corr.values, cmap="BrBG", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.values[i, j]) > 0.6 else INK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Spearman correlations, 2017 onwards")
    _save(fig, "09_correlations")
    within = []
    for ftype in ["3 ROOM", "4 ROOM", "5 ROOM"]:
        sub = eda.filter_data(modern, flat_types=[ftype])
        tab = eda.correlation_table(sub, [("floor_area_sqm", "resale_price"),
                                          ("storey_mid", "price_per_sqm"),
                                          ("remaining_lease_years", "price_per_sqm")])
        within.append(tab.assign(flat_type=ftype))
    within = pd.concat(within)
    within.to_csv(TABLE_DIR / "correlations_within_flat_type_2017on.csv", index=False)
    summary["correlations_all_2017on"] = corr["resale_price"].round(3).to_dict()
    summary["correlations_within_flat_type"] = [
        {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
        for r in within.to_dict("records")]

    # 11. Date-basis boundary ------------------------------------------------------------
    boundary = eda.date_basis_boundary(df)
    boundary.to_csv(TABLE_DIR / "date_basis_boundary_2012.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = [MUTED if b == "approval" else ACCENT for b in boundary["date_basis"]]
    ax.bar(boundary["month"].dt.strftime("%Y-%m"), boundary["transactions"], color=colors)
    ax.set_title("Monthly transactions around the March 2012 change "
                 "(grey: approval date, green: registration date)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _save(fig, "10_date_basis_boundary")
    before = boundary[boundary["date_basis"] == "approval"]
    after = boundary[boundary["date_basis"] == "registration"]
    summary["date_basis_boundary"] = {
        "avg_monthly_transactions_before": round(float(before["transactions"].mean())),
        "avg_monthly_transactions_after": round(float(after["transactions"].mean())),
        "median_price_before": float(before["median_price"].median()),
        "median_price_after": float(after["median_price"].median()),
    }

    # 12. Data quality follow-up --------------------------------------------------------
    dups = df[df["is_exact_duplicate"]]
    big = df[df["floor_area_sqm"] > 300]
    lease_issue = eda.lease_inconsistencies(df)
    outliers = eda.robust_outliers(df)
    before_lease = df[df["year"] < df["lease_commence_year"]]
    outliers[["month", "town", "flat_type", "flat_model", "floor_area_sqm", "resale_price",
              "robust_z"]].to_csv(TABLE_DIR / "price_outliers_robust_z5.csv", index=False)
    summary["quality"] = {
        "exact_duplicates": int(len(dups)),
        "exact_duplicates_pct": round(len(dups) / len(df) * 100, 3),
        "exact_duplicates_by_source": dups.groupby(
            "source_dataset", observed=True).size().astype(int).to_dict(),
        "large_flats": big[["month", "town", "flat_type", "flat_model", "block",
                            "street_name", "floor_area_sqm", "resale_price"]].astype(
            str).to_dict("records"),
        "lease_inconsistencies": lease_issue[[
            "month", "town", "block", "street_name", "lease_commence_year",
            "remaining_lease_years", "remaining_lease_estimate_years"]].astype(
            str).to_dict("records"),
        "sold_before_lease_start": int(len(before_lease)),
        "sold_before_lease_start_years": sorted(map(int, before_lease["year"].unique())),
        "robust_price_outliers_z5": int(len(outliers)),
        "robust_price_outliers_z5_pct": round(len(outliers) / len(df) * 100, 3),
        "robust_price_outliers_by_flat_model_top5": outliers["flat_model"].astype(
            str).value_counts().head(5).to_dict(),
    }

    (config.REPORTS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("Saved reports/eda_summary.json")
    return summary


def main() -> int:
    setup_logging()
    try:
        df = eda.load_resale()
        rpi = eda.load_price_index()
        build(df, rpi)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        log.error("EDA report failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
