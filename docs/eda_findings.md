# Exploratory Data Analysis: Findings (Milestone 3)

Data: 993,104 HDB resale transactions, Jan 1990 – Dec 2026, built on 15 Dec 2026.
All numbers below come from `python -m hdb.eda_report` and are stored in
`reports/eda_summary.json` and `reports/tables/`. Charts are in `reports/figures/`.

## How to reproduce

```powershell
python -m hdb.pipeline --skip-download   # if processed data is missing
python -m hdb.eda_report                 # charts, tables, summary
streamlit run app/eda_app.py             # interactive preview at http://localhost:8501
```

## Method (and why)

| Decision | Reason |
|---|---|
| Median, not mean | A few very expensive flats pull averages up. The median is the typical sale. |
| Partial months excluded | Dec 2026 has 935 rows (other 2026 months: about 2,100–2,200). It would make December look like a market crash. Periods with missing months are marked incomplete. |
| Price per sqm | Removes the effect of flat size, so towns and periods can be compared fairly. |
| Like-for-like comparison | Each flat's price per sqm is compared with the median for the same **town, flat type and year**. This removes most of the location, size-class and timing effects, so the storey and lease effects become visible. |
| 2017 onwards for storey and lease | Storey bands are consistent (3 floors) and the remaining lease is HDB's official figure. |
| Spearman correlation | Measures whether two values rise together without assuming a straight line. Less affected by extreme prices. |
| Nominal prices | No inflation adjustment yet. Long-run growth includes general inflation. |

**Correlation is not causation.** Every relationship below is an association in historical
data. Other factors (location, block age, layout, nearby amenities) can explain part of it.

## Comparisons that are not directly equivalent

These comparisons can mislead, and this is how each one is handled.

| Comparison | Why it can mislead | How it is handled |
|---|---|---|
| Median price over time | The mix of flats changes (more large flats today) | Also shown per sqm and for 4-room flats only |
| Towns by median price | Towns sell different flat sizes and ages | Price per sqm by default; option to compare within one flat type |
| Town growth between years | Newly eligible (newer) flats change the mix | Labelled "not a pure price change" |
| Flat types or sizes across many years | 1990 and 2026 prices would be mixed | Snapshot charts use one year at a time |
| Storey and lease effects | Location, flat type and timing differ | Like-for-like % (same town, flat type, year), 2017 onwards |
| Volume before vs after Mar 2012 | Month definition changes (approval → registration) | Marked on charts; volume not compared across it |
| 2026 vs earlier years | December 2026 is incomplete | Partial month excluded; 2026 marked incomplete |
| Correlation heatmap | Pools all years and towns, so it partly reflects the time trend | Stated under the chart |
| Our median vs official index | The official index adjusts for mix; a median does not | Compared by shape only (both rebased to 100) |

## Key findings

### 1. Prices move in long cycles

![Yearly median price](../reports/figures/01_yearly_median_price.png)

| Period | Median price | What happened |
|---|---|---|
| 1990 → 1997 | $52,500 → $290,000 | Rapid rise (×5.5) |
| 1997 → 2002 | $290,000 → $215,000 | Fall of 26% after the Asian Financial Crisis |
| 2002 → 2006 | about $215,000–228,000 | Flat |
| 2006 → 2013 | $228,000 → $455,000 | Doubled |
| 2013 → 2019 | $455,000 → $400,000 | Fell 12% |
| 2019 → 2025 | $400,000 → $628,000 | Rose 57% |

The 4-room-only median shows the same pattern (2019: $400,000 → 2025: $630,000), so the
recent rise is not just caused by a change in which flats are sold.

### 2. The market has levelled off since mid-2025

![Quarterly vs index](../reports/figures/02_quarterly_vs_price_index.png)

- Median price per sqm peaked at $6,549 in 2025 Q2. It was $6,438 in 2026 Q3, the latest
  complete quarter.
- HDB's official Resale Price Index tells the same story. Year-on-year growth fell from
  +9.7% (2024 Q4) to −0.6% (2026 Q3).
- The 2026 median *price* (Jan–Nov: $635,000) is slightly above 2025 ($628,000), while
  price *per sqm* is flat. More large and expensive flats are being sold (see finding 4),
  which lifts the median price without a real price increase.
- **Data check:** our simple median tracks the official index closely from 2009 to 2026.
  This confirms the cleaned data is sound. The gap in 2014–2020 is expected, because the
  official index adjusts for flat mix and a plain median does not.

### 3. The mix of flats has shifted to larger flats

![Flat type mix](../reports/figures/03_flat_type_mix.png)

3-room flats were 56% of resales in 1990 and 25% in 2025. 4-room flats rose from 24% to 43%.
A larger share of big flats raises the overall median even when prices of each type do not
change. **Lesson: compare within a flat type, or use price per sqm.**

### 4. Million-dollar resale flats became common

Sales at $1,000,000 or more: 2 in 2012, 82 in 2020, 1,593 in 2025 and 1,938 in Jan–Nov 2026.
These are nominal prices and concentrated in central towns and large flat types.

### 5. Location is linked to large price differences

![Town price per sqm](../reports/figures/04_town_price_per_sqm.png)

- 2025 median price per sqm: **Queenstown $9,842** (highest), Central Area $8,944,
  Bukit Timah $8,866, Bukit Merah $8,720. Lowest: **Choa Chu Kang $5,529**,
  Jurong West $5,608, Woodlands $5,724. That is a 1.8× gap.
- 2025 4-room median: Central Area $1,245,000 (68 sales), Queenstown $988,000,
  Toa Payoh $975,000, compared with Jurong West $545,000.
- Bukit Timah (54 sales in 2025) and Central Area (172) have few sales, so their figures
  are less reliable.

### 6. Fastest growth was in newer towns. Part of it is mix, not price

![Town growth](../reports/figures/05_town_growth.png)

Change in median price per sqm, 2017 → 2025: Sembawang +84.7%, Sengkang +63.8%,
Hougang +60.7%. Slowest: Central Area +19.2%, Marine Parade +21.6%, Clementi +28.1%.

**Caution:** these figures mix true price change with changes in *which* flats were sold.
Many newer flats in Sembawang and Sengkang became eligible for resale in recent years, and
newer flats sell for more per sqm. Milestone 4 models can separate these effects.

### 7. Higher floors are associated with higher prices

![Storey premium](../reports/figures/06_storey_premium.png)

Like-for-like price per sqm, 2017 onwards:

| Storey | 01–03 | 04–06 | 07–09 | 13–15 | 22–24 | 31–33 | 37–39 |
|---|---|---|---|---|---|---|---|
| vs similar flats | −6.2% | −2.5% | +0.1% | +5.5% | +11.8% | +31.0% | +34.2% |

The premium grows steadily with height. Above floor 40 it is lower again (+21% to +29%),
but there are few sales (19–270 per band), so that dip is uncertain.
Possible confounders: very tall blocks are often newer and in central locations.

### 8. Remaining lease: a clear example of confounding

![Lease raw vs adjusted](../reports/figures/07_lease_raw_vs_adjusted.png)

- **Raw view** (left): price per sqm looks U-shaped. Flats with under 50 years left
  ($5,441/sqm) seem to cost more per sqm than flats with 60–70 years ($4,823).
- **Like-for-like view** (right): the U disappears. Less remaining lease is associated with a
  lower price than similar flats: −7.3% (<50 years) rising steadily to +12.5% (90+ years).
  Lease length overlaps with flat age, design and condition, so this is not the effect of
  lease alone.
- **Why:** many of the oldest flats are in expensive central towns (e.g. Queenstown,
  Bukit Merah). Location hides the lease effect until we compare like with like.
  This is called **confounding**: a third factor (location) is linked to both variables.

### 9. Floor area is strongly linked to price across flat types, weakly within them

![Floor area vs price](../reports/figures/08_floor_area_vs_price.png)

- All flats: Spearman correlation between floor area and price is 0.60.
- Within one flat type it is weak: 3-room 0.22, 4-room 0.00, 5-room 0.04.
  Flats of the same type have similar sizes, so location, storey and lease explain most of
  their price differences.
- Larger flats have a slightly *lower* price per sqm (Spearman −0.14).

### 10. Correlations with resale price (2017 onwards, Spearman)

![Correlations](../reports/figures/09_correlations.png)

floor area 0.60 · year 0.44 · lease start year 0.42 · remaining lease 0.32 · storey 0.25.
None of these alone explains price well. Price depends on several factors together,
which is what Milestone 4 models will learn.

## Data quality follow-up (from Milestone 2)

| Issue | Rows | Finding | Decision |
|---|---|---|---|
| Exact duplicates | 2,017 (0.2%) | Spread across all periods. At most 5 identical rows. Identical flats in one block often sell in the same month. | Keep and flag. Milestone 4 tests whether dropping them changes results. |
| Floor area > 300 sqm | 2 | Both are **TERRACE** flats in Kallang/Whampoa (Jln Bahagia 307 sqm, 1997; Jln Ma'mor 366.7 sqm, 2024). The same blocks have other large units. | Genuine. Keep. |
| Official lease disagrees with lease start year | 1 | Blk 37 Teban Gdns Rd, Jan 2025: lease start 1981, but official remaining lease 40.1 years fits a 1966 start, which matches a 2015 sale from the same block. | Probably an error in `lease_commence_date`. Use the official remaining lease. |
| Sold before lease start year | 51 | All 1991–2011 (approval-date era), 1–2 years early. | Recording difference. Keep. Outside the ML period. |
| Robust price outliers (\|z\| > 5) | 941 (0.1%) | 518 are TERRACE flats; the rest are mostly old STANDARD/IMPROVED flats from the 1990s. | Plausible. Keep. Review in modelling. |

### Effect of the March 2012 date-definition change

![Date basis](../reports/figures/10_date_basis_boundary.png)

Average monthly transactions: 1,652 (Sep 2011 – Feb 2012, approval date) vs 2,181
(Mar – Aug 2012, registration date). Median price barely moves ($431,000 vs $441,400).
**Volume comparisons across March 2012 are not like-for-like; price comparisons are
much less affected.**

## Interactive dashboard (EDA preview)

`streamlit run app/eda_app.py` opens http://localhost:8501. Sidebar filters (years, flat types,
towns) apply to every tab unless a chart says otherwise. Every chart has a short explanation
underneath. Warning chips under the title show limitations that apply to the selected years.

| Tab | Contents |
|---|---|
| Overview | Key figures, price trend (yearly/quarterly/monthly, price or per sqm, optional split by flat type), median vs official index, transactions per year |
| Towns | Map and ranking for one year (all flat types or within one type), towns over time, growth between two years |
| Flat types | Price and price-per-sqm boxes for one year, summary table, flat type mix over time |
| Price drivers | Storey and lease like-for-like (2017+), floor area vs price for one year, correlation heatmap |
| Data quality | Coverage by year, partial 2026, March 2012 change, unusual records and decisions |
| Method & limitations | Method, correlation vs causation, full limitations list, data source and licence |

## Limitations

- Nominal prices (no inflation adjustment).
- Remaining lease before 2015 is estimated (average error 0.25–0.55 years against official
  values).
- Town-level location only. There are no coordinates, distance to MRT or amenities in v1.
- The map is approximate for Kallang/Whampoa and Central Area, which span several planning
  areas.
- Storey bands, not exact floors. Bands are 5 floors wide in 2012–2014.
- Like-for-like comparisons control for town, flat type and year only, not every factor.
- 2026 is incomplete (December partial).

## Conclusions

1. Resale prices move in long cycles. Since mid-2025 the market has been flat after a strong
   2020–2025 rise.
2. Comparisons must account for **mix**: which flat types, sizes, ages and towns are sold
   changes over time. Price per sqm, single-year snapshots and like-for-like comparisons
   reduce this problem.
3. Location, storey, remaining lease and flat size are all associated with price. Their
   effects overlap, which is a clear case for a model that considers them together.
4. The cleaned data agrees closely with HDB's official index. The few unusual records are
   explained and kept.

## Implications for Milestone 4 (no modelling done yet)

1. **Use 2017 onwards** for modelling, as planned.
2. Likely useful inputs: town, flat type, floor area, storey, remaining lease, flat model,
   transaction month.
3. Storey and lease effects are **non-linear**, so tree-based models may beat linear
   regression. A linear model would need transformed features.
4. **Time matters.** Prices rose fast until mid-2025 and then levelled off. A model trained
   on 2017–2024 and tested on 2026 may over-predict if it carries the rising trend forward.
   The temporal split will show this honestly.
5. Rare categories (1-room, multi-generation, terrace) have few sales. Expect larger errors
   for them.
