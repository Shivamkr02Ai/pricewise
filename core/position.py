"""Where does the owner's price sit against the market?"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Union

import numpy as np

NO_DATA_LABEL = "No market data"


def market_stats(
    my_unit_price: float, competitor_unit_prices: Iterable[float]
) -> Optional[Dict[str, Union[float, int, str]]]:
    """Min / median / max of competitor unit prices and the owner's percentile.

    percentile = share of competitors that are cheaper than the owner (0-100).
    Returns None when there are no usable competitor prices.
    """
    arr = np.array([float(x) for x in competitor_unit_prices], dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return None
    percentile = float((arr < my_unit_price).mean() * 100)
    if percentile <= 25:
        label = "Among the cheapest"
    elif percentile >= 75:
        label = "Among the most expensive"
    else:
        label = "Around the middle"
    return {
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "percentile": percentile,
        "label": label,
        "n": int(arr.size),
    }
