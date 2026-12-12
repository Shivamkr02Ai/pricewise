"""Price recommendation engine (rule based, every answer comes with a reason)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from .simulator import floor_price, projected_units, clamp_elasticity
from .units import to_base

RAISE, LOWER, KEEP = "RAISE", "LOWER", "KEEP"
UNDERPRICED_RATIO = 0.90   # my unit price below 90% of market median
OVERPRICED_RATIO = 1.10    # my unit price above 110% of market median
MAX_STEP = 0.10            # never move a price by more than 10% in one go
LOW_STOCK_DAYS = 7
LOW_STOCK_RAISE = 0.04
STABLE_TOLERANCE = 0.90    # sales within 10% of last month still count as stable


def inr(x: float) -> str:
    """Format rupees without decimals: 1234.5 -> '₹1,235'."""
    return f"₹{x:,.0f}"


def recommend_product(
    price: float,
    cost: float,
    pack_size: float,
    unit: str,
    stock: float,
    stats: Optional[Dict[str, Any]],
    units_recent: float,
    units_prev: float,
    min_margin: float = 0.15,
    elasticity: Optional[float] = None,
    festival: Optional[Tuple[str, int]] = None,
) -> Dict[str, Any]:
    """Recommend a price for one product.

    stats is the output of position.market_stats (per base-unit prices) or None.
    min_margin is a fraction (0.15 = 15%). The final price is never below
    cost * (1 + min_margin).
    """
    if not (price > 0 and cost > 0):
        raise ValueError("price and cost must both be greater than zero")
    base_qty, _ = to_base(pack_size, unit)
    my_unit = price / base_qty
    e = clamp_elasticity(elasticity)
    floor = floor_price(cost, min_margin)

    demand_ok = units_recent > 0 and units_recent >= STABLE_TOLERANCE * units_prev
    avg_daily = units_recent / 30.0
    stock_days = stock / avg_daily if avg_daily > 0 else math.inf

    suggested = float(price)
    reasons = []

    if stats is None:
        reasons.append("There is not enough market data for this product, so I am leaving the price as it is.")
    else:
        median_pack = stats["median"] * base_qty
        low_pack, high_pack = stats["min"] * base_qty, stats["max"] * base_qty
        ratio = my_unit / stats["median"]
        market = (
            f"Competitors sell the same quantity for about {inr(low_pack)} to {inr(high_pack)} "
            f"(middle {inr(median_pack)}); you sell at {inr(price)}."
        )
        if stock <= 0:
            reasons.append(f"{market} This product is out of stock, so a price change will not help right now.")
        elif ratio < UNDERPRICED_RATIO and demand_ok:
            suggested = min(median_pack, price * (1 + MAX_STEP))
            reasons.append(
                f"{market} You are cheaper than most of the market and customers are still buying, "
                f"so you are leaving money on the table. Raise the price step by step towards the market middle."
            )
        elif ratio < UNDERPRICED_RATIO:
            reasons.append(
                f"{market} You are already cheaper than the market but sales are not growing, "
                f"so price is not the problem. Keep the price and check visibility or stock."
            )
        elif stock_days < LOW_STOCK_DAYS and demand_ok and ratio <= OVERPRICED_RATIO:
            suggested = price * (1 + LOW_STOCK_RAISE)
            reasons.append(
                f"{market} Stock will last only about {stock_days:.0f} day(s) at the current sales speed "
                f"and demand is strong, so a small increase of {LOW_STOCK_RAISE*100:.0f}% is safe."
            )
        elif ratio > OVERPRICED_RATIO and demand_ok:
            reasons.append(
                f"{market} This is a premium product: customers keep buying at a higher price. "
                f"Premium product, do not compete on price."
            )
        elif ratio > OVERPRICED_RATIO:
            suggested = max(median_pack, price * (1 - MAX_STEP))
            reasons.append(
                f"{market} You are priced above the market and sales are falling or have stopped. "
                f"Lower the price towards the market middle to win customers back."
            )
        else:
            reasons.append(f"{market} Your price is close to the market middle, so keep it.")

    rounded = int(round(suggested))
    final = max(rounded, floor)
    guardrail = final > rounded
    if guardrail:
        reasons.append(
            f"Your minimum margin of {min_margin*100:.0f}% means the price cannot go below "
            f"{inr(floor)} (cost {inr(cost)} plus margin), so the safe price is {inr(final)}."
        )

    if final > price + 0.5:
        action = RAISE
    elif final < price - 0.5:
        action = LOWER
    else:
        action = KEEP

    if action == KEEP:
        profit_change = 0.0
    else:
        units_after = projected_units(units_recent, price, final, e)
        if action == LOWER:
            units_after = max(units_after, float(units_prev))  # a lower price should win back last month's sales
        profit_change = units_after * (final - cost) - units_recent * (price - cost)
        if units_recent > 0 or (action == LOWER and units_prev > 0):
            word = "more" if profit_change >= 0 else "less"
            tail = " if sales recover to last month's level" if action == LOWER else ""
            reasons.append(f"Expected effect: about {inr(abs(profit_change))} {word} profit per month{tail}.")

    if festival:
        name, days = festival
        when = "today" if days == 0 else f"in {days} day(s)"
        reasons.append(f"Festival alert: {name} is {when}, so demand is usually higher.")

    return {
        "action": action,
        "current_price": float(price),
        "recommended_price": float(final),
        "floor_price": float(floor),
        "guardrail_applied": bool(guardrail),
        "margin_before_pct": (price - cost) / price * 100,
        "margin_after_pct": (final - cost) / final * 100,
        "monthly_profit_change": float(profit_change),
        "reason": " ".join(reasons),
    }
