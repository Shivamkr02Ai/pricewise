"""Pack-size parsing and unit conversion.

Everything is converted to a base unit (kg, l or pcs) so that a 500 g pack and
a 1 kg pack can be compared fairly using the price per base unit.
"""
from __future__ import annotations

import math
import re
from typing import Optional, Tuple

UNIT_ALIASES = {
    "g": "g", "gm": "g", "gms": "g", "gram": "g", "grams": "g",
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg",
    "ml": "ml",
    "l": "l", "lt": "l", "ltr": "l", "ltrs": "l",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "pc": "pcs", "pcs": "pcs", "piece": "pcs", "pieces": "pcs",
}

# canonical unit -> (divisor to reach base unit, base unit)
_BASE = {
    "g": (1000.0, "kg"),
    "kg": (1.0, "kg"),
    "ml": (1000.0, "l"),
    "l": (1.0, "l"),
    "pcs": (1.0, "pcs"),
}

_UNIT_PATTERN = "|".join(re.escape(u) for u in sorted(UNIT_ALIASES, key=len, reverse=True))
_SIZE_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})(?![a-z])", re.IGNORECASE)


def normalize_unit(unit: object) -> str:
    """Return the canonical unit (g, kg, ml, l, pcs) or raise ValueError."""
    key = str(unit).strip().lower().rstrip(".")
    if key not in UNIT_ALIASES:
        raise ValueError(f"Unknown unit '{unit}'. Allowed units: g, kg, ml, l, pcs.")
    return UNIT_ALIASES[key]


def to_base(size: object, unit: object) -> Tuple[float, str]:
    """Convert a pack size to (quantity in base unit, base unit).

    Example: to_base(500, "g") -> (0.5, "kg").
    """
    try:
        size_f = float(size)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"Pack size '{size}' is not a number.") from None
    if not math.isfinite(size_f) or size_f <= 0:
        raise ValueError(f"Pack size must be greater than zero (got {size}).")
    divisor, base_unit = _BASE[normalize_unit(unit)]
    return size_f / divisor, base_unit


def unit_price(price: object, size: object, unit: object) -> float:
    """Price per base unit (per kg, per litre or per piece)."""
    try:
        price_f = float(price)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"Price '{price}' is not a number.") from None
    if not math.isfinite(price_f) or price_f < 0:
        raise ValueError(f"Price must be zero or more (got {price}).")
    qty, _ = to_base(size, unit)
    return price_f / qty


def parse_pack_size(text: object) -> Optional[Tuple[float, str]]:
    """Find a pack size inside text such as '500 g', '1kg', '2 L' or '6 pcs'.

    Returns (size, canonical unit) or None when nothing is found.
    """
    match = _SIZE_RE.search(str(text))
    if not match:
        return None
    return float(match.group(1)), UNIT_ALIASES[match.group(2).lower()]


def strip_size_from_name(text: object) -> str:
    """Lower-case a product name and remove its pack size and punctuation."""
    cleaned = _SIZE_RE.sub(" ", str(text)).lower()
    cleaned = re.sub(r"[^a-z0-9\u0900-\u097f]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()
