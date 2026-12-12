"""Link the owner's products to the same or comparable competitor products."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from .units import normalize_unit, strip_size_from_name, to_base

PREPARED_COLUMNS = [
    "competitor", "product_name", "clean_name", "base_unit", "base_qty",
    "pack_size", "unit", "price", "unit_price", "date",
]
MATCH_THRESHOLD = 80


def prepare_competitors(comps: pd.DataFrame) -> pd.DataFrame:
    """Add unit prices to competitor rows; skip rows that cannot be used."""
    rows = []
    for _, r in comps.iterrows():
        try:
            qty, base_unit = to_base(r["pack_size"], r["unit"])
            price = float(r["price"])
            unit = normalize_unit(r["unit"])
        except (ValueError, TypeError):
            continue
        if not math.isfinite(price) or price <= 0:
            continue
        rows.append({
            "competitor": str(r["competitor"]),
            "product_name": str(r["product_name"]),
            "clean_name": strip_size_from_name(r["product_name"]),
            "base_unit": base_unit,
            "base_qty": qty,
            "pack_size": float(r["pack_size"]),
            "unit": unit,
            "price": price,
            "unit_price": price / qty,
            "date": r["date"],
        })
    df = pd.DataFrame(rows, columns=PREPARED_COLUMNS)
    if df.empty:
        return df
    df = df.sort_values("date").drop_duplicates(
        subset=["competitor", "product_name", "pack_size", "unit"], keep="last"
    )
    return df.reset_index(drop=True)


def _empty_matches() -> pd.DataFrame:
    return pd.DataFrame(columns=PREPARED_COLUMNS + ["match_score"])


def match_products(
    products: pd.DataFrame,
    prepared: pd.DataFrame,
    threshold: float = MATCH_THRESHOLD,
) -> Dict[str, pd.DataFrame]:
    """Return {product_id: matched competitor rows}.

    A competitor row matches when the cleaned names are similar enough
    (score >= threshold) AND the base unit is the same (kg with kg, never kg
    with litres). Each competitor contributes at most one row: the best name
    match, then the pack size closest to the owner's pack.
    """
    result: Dict[str, pd.DataFrame] = {}
    for _, p in products.iterrows():
        pid = str(p["product_id"])
        try:
            qty, base_unit = to_base(p["pack_size"], p["unit"])
        except ValueError:
            result[pid] = _empty_matches()
            continue
        if prepared.empty:
            result[pid] = _empty_matches()
            continue
        cand = prepared[prepared["base_unit"] == base_unit]
        if cand.empty:
            result[pid] = _empty_matches()
            continue
        mine = strip_size_from_name(p["name"])
        scores = cand["clean_name"].map(lambda n: float(fuzz.token_set_ratio(mine, n)))
        hit = cand.assign(match_score=scores)
        hit = hit[hit["match_score"] >= threshold]
        if hit.empty:
            result[pid] = _empty_matches()
            continue
        hit = hit.assign(size_gap=np.abs(np.log(hit["base_qty"].astype(float) / qty)))
        hit = (
            hit.sort_values(["competitor", "match_score", "size_gap"], ascending=[True, False, True])
            .drop_duplicates("competitor", keep="first")
            .drop(columns="size_gap")
        )
        result[pid] = hit.reset_index(drop=True)
    return result
