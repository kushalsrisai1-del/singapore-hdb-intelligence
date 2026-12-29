"""Small town map for the front page: simpler borders and one record per planning area."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hdb import eda

TOLERANCE = 0.0006   # degrees (about 65 m): invisible at the size the map is drawn
OUTER_ISLANDS = {"WESTERN ISLANDS", "SOUTHERN ISLANDS", "NORTH-EASTERN ISLANDS"}  # no HDB towns
# Small coastal towns: the label sits beside the town, in the sea (longitude, latitude)
LABEL_AT_SEA = {"DOWNTOWN CORE": [103.893, 1.262], "MARINE PARADE": [103.935, 1.286]}
MIN_SIZE = 0.006     # degrees: smaller islands are left out of the drawing


def simplify(points: list, tolerance: float = TOLERANCE) -> list:
    """Fewer points along a line (Ramer-Douglas-Peucker). Start and end are kept."""
    p = np.asarray(points, dtype=float)[:, :2]
    keep = np.zeros(len(p), dtype=bool)
    keep[[0, -1]] = True
    todo = [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        line, rel = p[b] - p[a], p[a + 1:b] - p[a]
        length = np.hypot(*line)
        dist = (np.hypot(rel[:, 0], rel[:, 1]) if length == 0
                else np.abs(line[0] * rel[:, 1] - line[1] * rel[:, 0]) / length)
        i = int(dist.argmax())
        if dist[i] > tolerance:
            mid = a + 1 + i
            keep[mid] = True
            todo += [(a, mid), (mid, b)]
    return [[round(float(x), 4), round(float(y), 4)] for x, y in p[keep]]


def _centre(ring: list) -> list[float]:
    x, y = np.asarray(ring, dtype=float)[:, :2].T
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = cross.sum() * 3
    return [round(float(((x[:-1] + x[1:]) * cross).sum() / area), 4),
            round(float(((y[:-1] + y[1:]) * cross).sum() / area), 4)]


def load_areas(path: Path) -> dict:
    """Planning areas with simplified borders, without the outer islands.
    `cp` is where a chart puts the area's label."""
    features = []
    for f in json.loads(path.read_text("utf-8"))["features"]:
        if f["properties"]["PLN_AREA_N"] in OUTER_ISLANDS:
            continue
        g = f["geometry"]
        parts = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        rings = []
        for part in parts:
            if np.ptp(np.asarray(part[0], dtype=float)[:, :2], axis=0).max() < MIN_SIZE:
                continue
            ring = simplify(part[0])
            if len(ring) > 3:
                rings.append(ring)
        if not rings:
            continue
        biggest = max(rings, key=lambda r: np.ptp(np.asarray(r), axis=0).prod())
        name = f["properties"]["PLN_AREA_N"]
        features.append({
            "type": "Feature",
            "properties": {"name": name, "cp": LABEL_AT_SEA.get(name) or _centre(biggest)},
            "geometry": {"type": "MultiPolygon", "coordinates": [[r] for r in rings]}})
    return {"type": "FeatureCollection", "features": features}


def town_prices(affordability: pd.DataFrame, flat_type: str) -> pd.DataFrame:
    """Median price and sales in the last 12 months per town, most expensive first."""
    d = affordability[affordability["flat_type"] == flat_type]
    out = d.groupby("town", as_index=False).agg(
        median_price=("median_price", "first"), sales=("group_sales", "first"))
    out["low_sample"] = out["sales"] < eda.MIN_GROUP_SIZE
    return out.sort_values("median_price", ascending=False).reset_index(drop=True)


def price_counts(affordability: pd.DataFrame, town: str, flat_type: str,
                 step: int = 25_000) -> pd.DataFrame:
    """Sales of one town and flat type counted in wider price steps, without gaps."""
    d = affordability[(affordability["town"] == town) & (affordability["flat_type"] == flat_type)]
    if d.empty:
        return pd.DataFrame({"up_to": [], "sales": []})
    top = -(-d["price_band"] // step) * step
    counts = d.groupby(top)["sales"].sum()
    every = range(int(counts.index.min()), int(counts.index.max()) + step, step)
    counts = counts.reindex(every, fill_value=0)
    return pd.DataFrame({"up_to": counts.index, "sales": counts.to_numpy()})


def area_rows(prices: pd.DataFrame) -> list[dict]:
    """One row per planning area; a town that covers several areas appears on each and
    is `labelled` on one."""
    rows, label_on = [], {"CENTRAL AREA": "DOWNTOWN CORE", "KALLANG/WHAMPOA": "KALLANG"}
    for r in eda.planning_area_values(
            prices.rename(columns={"sales": "transactions"}), "median_price").itertuples():
        rows.append({"name": r.planning_area, "town": r.town, "value": int(r.median_price),
                     "sales": int(r.transactions),
                     "labelled": label_on.setdefault(r.town, r.planning_area) == r.planning_area})
    return rows
