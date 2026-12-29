"""Picture-like charts drawn with Apache ECharts: the price hill, the block of sales and the map.

Each function returns an ECharts option. The small JavaScript parts draw shapes and labels in
the visitor's browser.
"""

from __future__ import annotations

import json

import pandas as pd
import theme
from streamlit_echarts import JsCode

from hdb import town_map
from hdb.estimator import display_name

LABEL = "Source Sans, sans-serif"


def money(v: float) -> str:
    return f"${v:,.0f}"


def _tooltip(formatter: str, size: int = 15) -> dict:
    return {"confine": True, "backgroundColor": theme.c("bg"), "borderColor": theme.c("line"),
            "textStyle": {"color": theme.c("text"), "fontSize": size},
            "formatter": JsCode(formatter)}


# ---------------------------------------------------------------- price hill

def turning_points(values: list[float], cut: float = 0.1) -> list[int]:
    """Peaks and dips where the price turned by at least 10%, with the first and last point."""
    out, ext, up = [0], 0, None
    for i in range(1, len(values)):
        if up is None:
            if abs(values[i] / values[0] - 1) >= cut:
                up, ext = values[i] > values[0], i
        elif (values[i] > values[ext]) == up and values[i] != values[ext]:
            ext = i
        elif abs(values[i] / values[ext] - 1) >= cut:
            out.append(ext)
            up, ext = not up, i
    return out if len(values) == 1 else out + [len(values) - 1]


_TIP = """function (p) {
  var i = p[0].dataIndex, d = %s;
  for (var j = 0; j < p.length; j++) if (p[j].seriesName == 'sold') i = p[j].dataIndex;
  var r = d[i];
  return '<b>' + r[0] + '</b>' + (r[3] ? '' : ' (not complete yet)') + '<br/>$'
    + r[1].toLocaleString('en-SG') + ' %s<br/>' + r[2].toLocaleString('en-SG') + ' flats sold';
}"""
_MARKS = """function (p, api) {
  var c = api.coord([api.value(0), api.value(1)]), w = api.getWidth(), s = w < 700,
    end = api.value(4) == 2;
  var k = [{type: 'circle', shape: {cx: c[0], cy: c[1], r: 6.5},
    style: {fill: '%s', stroke: '%s', lineWidth: 2.5}}];
  if (!(s && api.value(4) == 0)) {
    var a = s && end ? 'right' : 'center', X = s && end ? Math.min(w - 20, c[0] + 8) : c[0];
    k.push({type: 'text', style: {text: api.value(2), x: X, y: c[1] - 30, align: a,
        verticalAlign: 'bottom', fill: '%s', font: '600 15px FONT'}},
      {type: 'text', style: {text: api.value(3), x: X, y: c[1] - 11, align: a,
        verticalAlign: 'bottom', fill: '%s', font: '15px FONT'}});
  }
  return {type: 'group', children: k, enterFrom: {style: {opacity: 0}}};
}""".replace("FONT", LABEL)
_CHANGES = """function (p, api) {
  var c = api.coord([api.value(0), api.value(1)]);
  if (api.getWidth() < 700) return;
  return {type: 'group', children: [
    {type: 'text', style: {text: api.value(2), x: c[0], y: c[1], align: 'center',
      verticalAlign: 'bottom', fill: '%s', font: '600 22px FONT'}},
    {type: 'text', style: {text: api.value(3), x: c[0], y: c[1] + 4, align: 'center',
      fill: '%s', font: '14px FONT'}}]};
}""".replace("FONT", LABEL)
_AMOUNTS = """function (p, api) {
  var c = api.coord([%d, api.value(1)]), pad = Math.min(88, Math.max(20, api.getWidth() * .045));
  return {type: 'text', style: {text: api.getWidth() < 700 && api.value(1) >= 1e5
      ? '$' + api.value(1) / 1000 + 'k' : '$' + api.value(1).toLocaleString('en-SG'),
    x: pad, y: c[1] - 4, verticalAlign: 'bottom', fill: '%s', font: '14px FONT'}};
}""".replace("FONT", LABEL)
_BUSIEST = """function (p, api) {
  var c = api.coord([api.value(0), api.value(1)]);
  return {type: 'text', style: {text: api.value(2), x: c[0] + Math.max(10, api.getWidth() * .013),
    y: c[1], verticalAlign: 'bottom', fill: '%s', font: '600 15px FONT'}};
}""".replace("FONT", LABEL)


def _ms(dates) -> list[int]:
    return [int(pd.Timestamp(v).timestamp() * 1000) for v in dates]


def hill(trend: pd.DataFrame, yearly: pd.DataFrame, column: str = "median_price",
         yearly_bars: bool = True, small: bool = False) -> dict:
    """Median price as a hill above the line and flats sold as bars below it.

    `trend` has one row per year, quarter or month; `yearly` gives the marked peaks and dips.
    """
    trend = trend[trend["transactions"] > 0]
    x, prices = _ms(trend["period_start"]), trend[column].round().tolist()
    sold, done = trend["transactions"].tolist(), trend["is_complete"].tolist()
    names = trend["period"].astype(str).tolist()
    solid = max((i for i, ok in enumerate(done) if ok), default=-1) + 1  # the rest is dotted
    full = yearly[yearly["is_complete"]]
    year_prices, year_x = full[column].round().tolist(), _ms(full["period_start"])
    year_names = full["period"].astype(str).tolist()
    top = max(prices) * 1.16
    step = 200_000 if top > 100_000 else 2_000
    busiest = max(range(solid or len(x)), key=lambda i: sold[i])

    marks, changes = [], []
    turns = turning_points(year_prices) if year_prices else []
    for before, i in zip(turns, turns[1:], strict=False):
        rise = (year_prices[i] / year_prices[before] - 1) * 100
        last = i == len(year_prices) - 1
        marks.append([year_x[i], year_prices[i], year_names[i], money(year_prices[i]),
                      2 if last else int(rise > 0)])
        low = min(year_prices[i], year_prices[before])
        if low > 0.2 * top:
            changes.append([(year_x[i] + year_x[before]) / 2, low * 0.5,
                            f"{'Up' if rise > 0 else 'Down'} {abs(rise):.0f}%",
                            f"{year_names[before]} to {year_names[i]}"])

    span = (x[-1] - x[0]) or 365 * 86_400_000
    first, last = trend["period_start"].iloc[0].year, trend["period_start"].iloc[-1].year
    marked_years = [_ms([f"{y}-01-01"])[0] for y in range(first + 1, last + 1) if y % 5 == 0]
    if not marked_years:
        marked_years = _ms([f"{y}-01-01" for y in range(first, last + 1)])
    time_axis = {"type": "time", "min": x[0], "max": x[-1] + span * 0.035,
                 "axisTick": {"show": False}, "splitLine": {"show": False}}
    rows = [[n, p, s, int(ok)] for n, p, s, ok in zip(names, prices, sold, done, strict=True)]
    what = "median price" if column == "median_price" else "per square metre"
    hidden = {"silent": True, "animation": False}
    option = {
        "backgroundColor": "transparent", "textStyle": {"fontFamily": theme.FONT},
        "axisPointer": {"link": [{"xAxisIndex": "all"}],
                        "lineStyle": {"color": theme.c("text"), "type": "solid", "width": 1}},
        "tooltip": {"trigger": "axis"} | _tooltip(_TIP % (json.dumps(rows), what)),
        "grid": [{"left": 0, "right": 0, "top": "13%", "height": "51%"},
                 {"left": 0, "right": 0, "top": "73%", "bottom": 8}],
        "xAxis": [
            time_axis | {"gridIndex": 0, "position": "bottom",
                         "axisLine": {"lineStyle": {"color": theme.c("text"), "width": 2}},
                         "axisLabel": {"color": theme.c("text"), "fontSize": 15, "margin": 12,
                                       "formatter": "{yyyy}", "hideOverlap": True,
                                       "customValues": marked_years}},
            time_axis | {"gridIndex": 1, "position": "top", "axisLine": {"show": False},
                         "axisLabel": {"show": False}}],
        "yAxis": [{"gridIndex": 0, "min": 0, "max": top, "interval": step,
                   "axisLabel": {"show": False},
                   "splitLine": {"lineStyle": {"color": theme.c("grid")}}},
                  {"gridIndex": 1, "inverse": True, "min": 0, "splitNumber": 2,
                   "axisLabel": {"show": False}, "splitLine": {"show": False}}],
        "series": [
            {"name": "price", "type": "line", "symbol": "none", "z": 2,
             "data": [list(p) for p in zip(x[:solid], prices[:solid], strict=True)],
             "lineStyle": {"color": theme.c("hilltop"), "width": 4},
             "areaStyle": {"color": theme.c("hill"), "opacity": 1},
             "animationDuration": 1100, "animationEasing": "cubicOut",
             "emphasis": {"disabled": True}},
            {"type": "custom", "data": marks, "silent": True, "z": 7, "animationDelay": 900,
             "animationDuration": 300, "renderItem": JsCode(_MARKS % tuple(
                 theme.c(k) for k in ("lit", "bg", "text", "text2")))},
            {"name": "part", "type": "line", "symbol": "none", "z": 2, "animationDelay": 1000,
             "data": [list(p) for p in zip(x[max(solid - 1, 0):], prices[max(solid - 1, 0):],
                                           strict=True)],
             "lineStyle": {"color": theme.c("hilltop"), "width": 3, "type": "dotted"},
             "areaStyle": {"color": theme.c("hill"), "opacity": 0.35}},
            hidden | {"type": "custom", "data": changes, "z": 5,
                      "renderItem": JsCode(_CHANGES % (theme.c("on"), theme.c("on2")))},
            hidden | {"type": "custom", "z": 6,
                      "data": [[0, v] for v in range(step, int(top), step)],
                      "renderItem": JsCode(_AMOUNTS % (x[0], theme.c("muted")))},
            {"name": "sold", "type": "bar", "xAxisIndex": 1, "yAxisIndex": 1,
             "data": [{"value": [a, n], "itemStyle": {
                 "color": theme.c("lit" if i == busiest else "vol"),
                 "opacity": 1 if done[i] else 0.5}}
                 for i, (a, n) in enumerate(zip(x, sold, strict=True))],
             "itemStyle": {"borderRadius": [0, 0, 2, 2]},
             "emphasis": {"itemStyle": {"color": theme.c("accent")}},
             "animationDuration": 600, "animationDelay": 500}
            | ({"barWidth": "62%"} if yearly_bars else {}),
            hidden | {"type": "custom", "xAxisIndex": 1, "yAxisIndex": 1, "z": 6,
                      "data": [[x[busiest], sold[busiest],
                                f"{names[busiest]}: {sold[busiest]:,} flats sold, the most"]],
                      "renderItem": JsCode(_BUSIEST % theme.c("text"))}]}
    if small:  # position only: room for the amounts
        above, below = option["grid"]
        option["grid"] = [above | {"top": "15%", "height": "46%", "left": 48},
                          below | {"top": "75%", "left": 48}]
    return option


# ---------------------------------------------------------------- block of sales

BLOCK, PER_FLOOR = 20_000, 3  # one block per $20,000 and three windows to a floor
_WINDOW = """function (p, api) {
  var c = api.coord([api.value(0), api.value(1)]), s = api.size([1, 1]), g = s[0] * 0.14,
    w = (s[0] - g) / 3, h = s[1];
  return {type: 'rect', shape: {x: c[0] - s[0] / 2 + g / 2 + api.value(2) * w, y: c[1] - h,
      width: Math.max(1, w - (w < 7 ? 1 : 2)), height: Math.max(1, h - (w < 7 ? 1.5 : 2.5)), r: 1},
    style: {fill: %s[api.value(3)]}, emphasis: {style: {fill: 'white'}},
    enterFrom: {style: {opacity: 0}}};
}"""
_THIS_FLAT = """function (p, api) {
  var c = api.coord([api.value(0), 0]), t = api.coord([api.value(0), %d]),
    right = c[0] > api.getWidth() - 80;
  return {type: 'group', children: [
    {type: 'line', shape: {x1: c[0], y1: c[1], x2: c[0], y2: t[1] - 4},
      style: {stroke: '%s', lineWidth: 2}},
    {type: 'text', style: {text: 'This flat', x: c[0] + (right ? -8 : 8), y: t[1] - 6,
      align: right ? 'right' : 'left', fill: '%s', font: '600 15px FONT'}}]};
}""".replace("FONT", LABEL)
_PRICE_MARK = """function (p, api) {
  var c = api.coord([api.value(0), 0]);
  return {type: 'group', children: [
    {type: 'line', shape: {x1: 0, y1: c[1], x2: p.coordSys.width, y2: c[1]},
      style: {stroke: '%s', lineWidth: 1}},
    {type: 'text', style: {text: p.coordSys.width < 600 && !/00k$/.test(api.value(2)) ? ''
      : api.value(2), x: c[0], y: c[1] + 8, align: 'center', fill: '%s', font: '14px FONT'}}]};
}""".replace("FONT", LABEL)


def sales_block(sales: pd.DataFrame, closest: int, price: float, low: float, high: float,
                small: bool = False) -> dict:
    """One window for each real sale, stacked by price, with a line at the estimate.

    `sales` lists the closest sales first; `low` and `high` are the likely range.
    """
    sales = sales.reset_index(drop=True)
    first = int(min(sales["resale_price"].min(), price) // BLOCK)
    last = int(max(sales["resale_price"].max(), price) // BLOCK)
    d = sales.assign(block_no=(sales["resale_price"] // BLOCK).astype(int) - first,
                     near=sales.index < closest)
    d = d.sort_values(["block_no", "near", "resale_price"], ascending=[True, False, True])
    windows = []
    for block, group in d.groupby("block_no"):
        for k, r in enumerate(group.itertuples()):
            kind = 2 if r.near else 1 if low <= r.resale_price <= high else 0
            windows.append([int(block), k // PER_FLOOR, k % PER_FLOOR, kind,
                            f"{r.month:%b %Y}, {r.block} {display_name(r.street_name)}<br>"
                            f"<b>{money(r.resale_price)}</b>"])
    floors = max(w[1] for w in windows) + 1
    wide = (last - first) * BLOCK > 450_000
    marks = [[v / BLOCK - first - 0.5, 0, f"${v // 1000}k"]
             for v in range((first * BLOCK // 50_000 + 1) * 50_000, (last + 1) * BLOCK, 50_000)
             if not (small and wide) or v % 200_000 == 0]
    still = {"type": "custom", "silent": True, "animation": False}
    return {
        "backgroundColor": "transparent", "textStyle": {"fontFamily": theme.FONT},
        "grid": {"left": 0, "right": 0, "top": 14, "bottom": 26},
        "tooltip": _tooltip("function (p) { return p.value[4] || ''; }", 14),
        "xAxis": {"type": "value", "min": -0.5, "max": last - first + 0.5, "interval": 1,
                  "show": False},
        "yAxis": {"type": "value", "min": 0, "max": floors, "show": False},
        "series": [
            {"type": "custom", "data": windows, "encode": {"x": 0, "y": 1},
             "renderItem": JsCode(_WINDOW % [theme.c(k) for k in ("dim", "mid", "lit")]),
             "animationDuration": 350,
             "animationDelay": JsCode("function (i) { return i * 1.1; }")},
            still | {"data": [[price / BLOCK - first - 0.5, 0]],
                     "renderItem": JsCode(_THIS_FLAT % (floors, theme.c("on"), theme.c("on")))},
            still | {"data": marks,
                     "renderItem": JsCode(_PRICE_MARK % (theme.c("dim"), theme.c("on2")))}]}


# ---------------------------------------------------------------- town maps

_TOWN_TIP = """function (p) {
  if (!p.data || !p.data.town) return p.name + '<br/>No sales of this flat type';
  return '<b>' + p.data.label.formatter.replace('\\n', '') + '</b><br/>$'
    + p.data.value.toLocaleString('en-SG') + ' median price<br/>'
    + p.data.sales.toLocaleString('en-SG') + ' sales'
    + (p.data.sales < 30 ? ' (few: less reliable)' : '');
}"""
_PSM_TIP = """function (p) {
  return p.data && p.data.town ? '<b>' + p.data.label.formatter.replace('\\n', '')
    + '</b><br/>$' + Math.round(p.data.value).toLocaleString('en-SG') + ' per square metre'
    : p.name;
}"""


def _areas(prices: pd.DataFrame, low: float, high: float) -> list[dict]:
    rows = []
    for row in town_map.area_rows(prices):
        strong = high > low and (row["value"] - low) / (high - low) > 0.42
        at_sea = row["name"] in town_map.LABEL_AT_SEA
        rows.append(row | {"label": {
            "show": row["labelled"], "formatter": display_name(row["town"]).replace("/", "/\n"),
            "color": theme.c("bg") if strong and not at_sea else theme.c("text")}})
    return rows


def _for_phones(option: dict, small: list[dict], extra: dict | None = None) -> dict:
    """Phones have no room for the names of all towns."""
    data = option["series"][0]["data"]
    return {"baseOption": option, "media": [
        {"query": {"maxWidth": 520}, "option": {"series": [(extra or {}) | {"data": small}]}},
        {"option": {"series": [{"data": data}]}}]}


def price_map(prices: pd.DataFrame, chosen: str) -> dict:
    """Median price per town for one flat type, with the chosen town outlined."""
    low, high = prices["median_price"].min(), prices["median_price"].max()
    data = []
    for row in _areas(prices, low, high):
        picked = row["town"] == chosen
        data.append(row | {
            "label": row["label"] | {"fontWeight": 600 if picked else 400},
            "itemStyle": {"borderColor": theme.c("text" if picked else "bg"),
                          "borderWidth": 3 if picked else 1},
            "z": 3 if picked else 2})
    data.sort(key=lambda d: d["town"] == chosen)  # drawn last, so its outline is complete
    small = [d | {"label": d["label"] | {"show": d["label"]["show"] and d["town"] == chosen}}
             for d in data]
    return _for_phones({
        "backgroundColor": "transparent", "textStyle": {"fontFamily": theme.FONT},
        "tooltip": {"trigger": "item"} | _tooltip(_TOWN_TIP, 14)
        | {"backgroundColor": theme.c("surface")},
        "visualMap": {"min": low, "max": max(high, low + 1), "calculable": False,
                      "orient": "horizontal", "right": 0, "bottom": 0, "itemWidth": 10,
                      "itemHeight": 120, "text": [f"${high / 1000:,.0f}k", f"${low / 1000:,.0f}k"],
                      "inRange": {"color": theme.c("scale")},
                      "textStyle": {"color": theme.c("text2"), "fontSize": 13}},
        "series": [{
            "type": "map", "map": "hdb_towns", "roam": False, "aspectScale": 1,
            "left": 0, "right": 0, "top": 0, "bottom": 36, "data": data, "selectedMode": False,
            "itemStyle": {"areaColor": theme.c("surface" if theme.mode() == "dark" else "grid"),
                          "borderColor": theme.c("bg"), "borderWidth": 1},
            "label": {"show": False, "fontSize": 12}, "labelLayout": {"hideOverlap": True},
            "emphasis": {"itemStyle": {"areaColor": "inherit", "borderWidth": 3,
                                       "borderColor": theme.c("second")},
                         "label": {"color": "inherit"}},
            "animationDurationUpdate": 400}]}, small)


def psm_map(groups: pd.DataFrame) -> dict:
    """Median price per square metre per town (rows from eda.group_summary)."""
    prices = pd.DataFrame({"town": groups["town"], "median_price": groups["median_psm"],
                           "sales": groups["transactions"]})
    low, high = prices["median_price"].min(), prices["median_price"].max()
    data = _areas(prices, low, high)
    small = [d | {"label": d["label"] | {"show": False}} for d in data]
    return _for_phones({
        "backgroundColor": "transparent", "textStyle": {"fontFamily": theme.FONT},
        "tooltip": _tooltip(_PSM_TIP),
        "visualMap": {"min": low, "max": max(high, low + 1), "calculable": False,
                      "orient": "horizontal", "right": 0, "bottom": 0, "itemWidth": 10,
                      "itemHeight": 140, "text": [money(high), money(low)],
                      "inRange": {"color": theme.c("scale")},
                      "textStyle": {"color": theme.c("text2"), "fontSize": 14}},
        "series": [{
            "type": "map", "map": "hdb_towns", "aspectScale": 1,
            "layoutCenter": ["50%", "48%"], "layoutSize": "162%", "data": data,
            "selectedMode": False,
            "itemStyle": {"areaColor": theme.c("land"), "borderColor": theme.c("bg"),
                          "borderWidth": 1},
            "label": {"show": False, "fontSize": 13}, "labelLayout": {"hideOverlap": True},
            "emphasis": {"itemStyle": {
                "areaColor": "inherit", "borderWidth": 3,
                "borderColor": theme.c("lit" if theme.mode() == "dark" else "text")},
                "label": {"color": "inherit"}}}]}, small, {"label": {"show": False}})


def price_spread(counts: pd.DataFrame, median: float, step: int = 25_000) -> dict:
    """How many flats sold at each price; the bar with the median price is highlighted."""
    bars = [{"value": int(r.sales), "itemStyle": {"color": theme.c(
        "accent" if r.up_to - step < median <= r.up_to else "accent_soft")}}
        for r in counts.itertuples()]
    return {
        "backgroundColor": "transparent", "textStyle": {"fontFamily": theme.FONT},
        "grid": {"left": 0, "right": 0, "top": 4, "bottom": 22},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "none"}} | _tooltip(
            "function (p) { return p[0].value + ' sales up to ' + p[0].name; }", 13),
        "xAxis": {"type": "category", "data": [f"${v / 1000:,.0f}k" for v in counts["up_to"]],
                  "axisTick": {"show": False},
                  "axisLine": {"lineStyle": {"color": theme.c("line")}},
                  "axisLabel": {"color": theme.c("muted"), "fontSize": 12, "hideOverlap": True,
                                "showMinLabel": True}},
        "yAxis": {"show": False},
        "series": [{"type": "bar", "data": bars, "barCategoryGap": "18%",
                    "itemStyle": {"borderRadius": [2, 2, 0, 0]}}]}
