"""What-if simulator: 'If I change this price by X%, what happens?'"""
from __future__ import annotations

import math
from typing import Dict, Optional, Union

DEFAULT_ELASTICITY = -1.2
MIN_ELASTICITY, MAX_ELASTICITY = -3.0, -0.2


def clamp_elasticity(elasticity: Optional[float]) -> float:
    """Use the default when unknown; keep estimates in a sensible range."""
    if elasticity is None or not math.isfinite(float(elasticity)):
        return DEFAULT_ELASTICITY
    return min(max(float(elasticity), MIN_ELASTICITY), MAX_ELASTICITY)


def projected_units(units: float, old_price: float, new_price: float, elasticity: Optional[float]) -> float:
    """Constant-elasticity demand: units * (new/old) ** elasticity."""
    if units <= 0 or old_price <= 0 or new_price <= 0:
        return max(float(units), 0.0)
    return float(units) * (new_price / old_price) ** clamp_elasticity(elasticity)


def floor_price(cost: float, min_margin: float) -> int:
    """Lowest allowed price: cost plus the owner's minimum margin (rounded up)."""
    return int(math.ceil(cost * (1 + min_margin) - 1e-9))


def simulate(
    price: float,
    cost: float,
    units: float,
    change_pct: float,
    elasticity: Optional[float] = None,
    min_margin: float = 0.15,
) -> Dict[str, Union[float, bool]]:
    """Estimate monthly revenue, profit and margin after a price change.

    The new price never goes below cost + minimum margin; `clamped` tells the
    caller when that guardrail changed the requested price.
    """
    e = clamp_elasticity(elasticity)
    requested = price * (1 + change_pct / 100.0)
    floor = floor_price(cost, min_margin)
    new_price = max(int(round(requested)), floor)
    clamped = int(round(requested)) < floor
    new_units = projected_units(units, price, new_price, e)
    old_revenue, new_revenue = units * price, new_units * new_price
    old_profit, new_profit = units * (price - cost), new_units * (new_price - cost)
    return {
        "new_price": float(new_price),
        "clamped": clamped,
        "floor_price": float(floor),
        "elasticity_used": e,
        "old_units": float(units),
        "new_units": float(new_units),
        "old_revenue": float(old_revenue),
        "new_revenue": float(new_revenue),
        "revenue_change": float(new_revenue - old_revenue),
        "old_profit": float(old_profit),
        "new_profit": float(new_profit),
        "profit_change": float(new_profit - old_profit),
        "old_margin_pct": float((price - cost) / price * 100) if price else 0.0,
        "new_margin_pct": float((new_price - cost) / new_price * 100) if new_price else 0.0,
    }
