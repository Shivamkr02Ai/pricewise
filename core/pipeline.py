"""Glue: runs matching, price position and recommendations for every product."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .demand import nearest_festival
from .elasticity import estimate_elasticity
from .matching import match_products, prepare_competitors
from .position import NO_DATA_LABEL, market_stats
from .recommend import recommend_product
from .units import to_base


def run_analysis(
    products: pd.DataFrame,
    sales: pd.DataFrame,
    comps: pd.DataFrame,
    min_margin: float,
) -> Dict[str, Any]:
    """Analyse every product. min_margin is a fraction (0.15 = 15%).

    Expects cleaned data (see data_io). Returns a dict with:
      results  - one row per product (DataFrame)
      matches  - {product_id: matched competitor rows}
      festival - (name, days) or None
      ref_date - the 'today' used for the last-30-days windows
    """
    ref_date = sales["date"].max() if len(sales) else pd.NaT
    if pd.isna(ref_date):
        ref_date = pd.Timestamp.today().normalize()
    festival = nearest_festival(ref_date.date())

    matches = match_products(products, prepare_competitors(comps))
    sales_by = {str(k): g for k, g in sales.groupby("product_id")} if len(sales) else {}
    empty_sales = sales.iloc[0:0]
    day = pd.Timedelta(days=30)

    rows = []
    for _, p in products.iterrows():
        pid = str(p["product_id"])
        base_qty, _ = to_base(p["pack_size"], p["unit"])
        my_unit = p["current_price"] / base_qty
        matched = matches.get(pid)
        has_match = matched is not None and len(matched) > 0
        stats = market_stats(my_unit, matched["unit_price"].tolist()) if has_match else None

        s = sales_by.get(pid, empty_sales)
        recent = float(s.loc[s["date"] > ref_date - day, "units_sold"].sum())
        prev = float(s.loc[(s["date"] <= ref_date - day) & (s["date"] > ref_date - 2 * day), "units_sold"].sum())
        elasticity = estimate_elasticity(s)

        rec = recommend_product(
            price=float(p["current_price"]), cost=float(p["cost"]),
            pack_size=float(p["pack_size"]), unit=p["unit"], stock=float(p["stock"]),
            stats=stats, units_recent=recent, units_prev=prev,
            min_margin=min_margin, elasticity=elasticity, festival=festival,
        )
        rows.append({
            "product_id": pid,
            "name": p["name"],
            "pack_size": float(p["pack_size"]),
            "unit": p["unit"],
            "pack_label": f"{p['pack_size']:g} {p['unit']}",
            "cost": float(p["cost"]),
            "stock": float(p["stock"]),
            "units_30d": recent,
            "units_prev_30d": prev,
            "elasticity": elasticity,
            "position_label": stats["label"] if stats else NO_DATA_LABEL,
            "percentile": stats["percentile"] if stats else None,
            "market_low": stats["min"] * base_qty if stats else None,
            "market_median": stats["median"] * base_qty if stats else None,
            "market_high": stats["max"] * base_qty if stats else None,
            "n_competitors": stats["n"] if stats else 0,
            "match_confidence": float(matched["match_score"].mean()) if has_match else None,
            **rec,
        })
    return {"results": pd.DataFrame(rows), "matches": matches, "festival": festival, "ref_date": ref_date}
