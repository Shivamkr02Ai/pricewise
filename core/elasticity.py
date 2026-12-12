"""Estimate price elasticity of demand from the owner's own sales history."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

MIN_POINTS = 10
MIN_DISTINCT_PRICES = 3
LOW, HIGH = -3.0, -0.2


def estimate_elasticity(sales: Optional[pd.DataFrame]) -> Optional[float]:
    """Log-log regression of units_sold on price for ONE product.

    Needs at least 10 usable days with at least 3 different prices, otherwise
    returns None. A flat or upward slope is noise, so it also returns None.
    The result is clamped to [-3, -0.2].
    """
    if sales is None or len(sales) < MIN_POINTS:
        return None
    d = sales[(sales["price"] > 0) & (sales["units_sold"] > 0)]
    if len(d) < MIN_POINTS or d["price"].round(2).nunique() < MIN_DISTINCT_PRICES:
        return None
    x = np.log(d["price"].astype(float).to_numpy())
    y = np.log(d["units_sold"].astype(float).to_numpy())
    if np.ptp(x) == 0:
        return None
    slope = float(np.polyfit(x, y, 1)[0])
    if not np.isfinite(slope) or slope >= 0:
        return None
    return float(np.clip(slope, LOW, HIGH))
