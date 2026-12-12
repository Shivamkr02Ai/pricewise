"""Create SYNTHETIC demo data (not real market prices).

Usage:  python generate_sample_data.py [--today YYYY-MM-DD]

Writes data/my_products.csv, data/my_sales.csv and data/competitor_prices.csv.
All of it is DEMO DATA (synthetic) so the project never needs scraping.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from core.units import to_base

DATA_DIR = Path(__file__).resolve().parent / "data"
COMPETITORS = ["FreshMart", "QuickKart", "Sharma Wholesale", "MegaBazaar"]

# id, name, size, unit, market price per base unit (INR), scenario, base units/day, stock
CATALOGUE = [
    ("P01", "Basmati Rice", 1, "kg", 120, "under", 5, 200),
    ("P02", "Sona Masoori Rice", 5, "kg", 62, "over", 3, 90),
    ("P03", "Wheat Atta", 5, "kg", 48, "near", 6, 150),
    ("P04", "Sunflower Oil", 1, "l", 150, "under", 6, 180),
    ("P05", "Mustard Oil", 1, "l", 175, "over", 4, 100),
    ("P06", "Iodised Salt", 1, "kg", 28, "near", 8, 300),
    ("P07", "White Sugar", 1, "kg", 46, "under", 7, 250),
    ("P08", "Tea Powder", 250, "g", 440, "premium", 4, 80),
    ("P09", "Toor Dal", 1, "kg", 165, "under", 5, 160),
    ("P10", "Moong Dal", 500, "g", 125, "near", 6, 5),
    ("P11", "Chana Dal", 1, "kg", 98, "over", 4, 120),
    ("P12", "Red Chilli Powder", 200, "g", 380, "under", 3, 70),
    ("P13", "Turmeric Powder", 200, "g", 260, "premium", 3, 60),
    ("P14", "Coriander Powder", 200, "g", 220, "near", 2, 50),
    ("P15", "Cream Biscuits", 300, "g", 140, "over", 5, 90),
    ("P16", "Glucose Biscuits", 250, "g", 160, "near", 6, 110),
    ("P17", "Detergent Powder", 1, "kg", 110, "near", 4, 130),
    ("P18", "Dishwash Liquid", 500, "ml", 220, "over", 3, 70),
    ("P19", "Bath Soap", 4, "pcs", 38, "near", 5, 140),
    ("P20", "Toothpaste", 200, "g", 450, "near", 4, 90),
    ("P21", "Instant Noodles", 12, "pcs", 14, "near", 5, 100),
    ("P22", "Ghee", 500, "g", 650, "premium", 3, 60),
    ("P23", "Peanut Butter", 340, "g", 380, "near", 2, 40),
    ("P24", "Imported Dragonfruit Chips", 100, "g", 900, "near", 1, 30),
    ("P25", "Seasonal Mango Pickle", 400, "g", 300, "near", 2, 0),
]
LOW_STOCK = {"P10": 5}
NO_SALES = {"P14"}          # product with zero sales
LOSS_MAKER = {"P23"}        # priced almost at cost (guardrail demo)
NO_COMPETITOR = {"P24"}     # product nobody else sells
OUT_OF_STOCK = {"P25"}
SALES_TREND = {"under": 1.25, "over": 0.6, "premium": 1.1, "near": 1.0}
PRICE_MULT = {"under": 0.82, "over": 1.22, "premium": 1.20, "near": 1.0}


def _pack_in_nice_units(base_unit: str, qty: float) -> Tuple[float, str]:
    if base_unit == "pcs":
        return float(max(1, round(qty))), "pcs"
    if qty < 1:
        return float(round(qty * 1000)), "g" if base_unit == "kg" else "ml"
    return round(qty, 3), base_unit


def generate(data_dir: Path = DATA_DIR, seed: int = 42, today: Optional[date] = None):
    """Write the three demo CSV files and return them as DataFrames."""
    rng = np.random.default_rng(seed)
    today = today or date.today()
    products, comp_rows, sales_rows = [], [], []

    for pid, name, size, unit, mkt, scen, base, stock in CATALOGUE:
        qty, base_unit = to_base(size, unit)
        mult = PRICE_MULT[scen] + (rng.uniform(-0.03, 0.03) if scen == "near" else 0.0)
        market_pack = mkt * qty
        price = max(1, int(round(market_pack * mult)))
        cost = round(market_pack * (0.72 if scen == "near" else 0.68), 1)
        if pid in LOSS_MAKER:
            cost = round(price * 0.97, 1)
        trend = 1.2 if pid in LOW_STOCK else SALES_TREND[scen]
        if pid in LOW_STOCK:
            stock = LOW_STOCK[pid]
        if pid in OUT_OF_STOCK:
            stock = 0
        products.append((pid, name, size, unit, cost, price, stock))

        if pid not in NO_COMPETITOR:
            n = int(rng.integers(3, 5))
            for comp in rng.choice(COMPETITORS, n, replace=False):
                factor = float(rng.choice([0.5, 1.0, 1.0, 2.0]))
                c_size, c_unit = _pack_in_nice_units(base_unit, qty * factor)
                real_qty, _ = to_base(c_size, c_unit)
                unit_price = mkt * (1 + rng.normal(0, 0.06))
                if real_qty > qty * 1.5:
                    unit_price *= 0.97   # bigger packs are a little cheaper per unit
                elif real_qty < qty * 0.75:
                    unit_price *= 1.03
                c_price = max(1, int(round(unit_price * real_qty)))
                s = f"{c_size:g}"
                variant = int(rng.integers(0, 3))
                shown = [f"{name} {s}{c_unit}", f"{name} ({s} {c_unit})", f"{name.upper()} {s} {c_unit}"][variant]
                age = int(rng.integers(0, 6))
                comp_rows.append((str(comp), shown, c_size, c_unit, c_price, (today - timedelta(days=age)).isoformat()))

        if pid not in NO_SALES:
            week_mult = {}
            for d in range(89, -1, -1):
                week = d // 7
                pm = 1.0 if week == 0 else week_mult.setdefault(week, float(rng.choice([0.95, 1.0, 1.05])))
                mean = base * (trend if d < 30 else 1.0) * (pm ** -1.3)
                sales_rows.append(((today - timedelta(days=d)).isoformat(), pid, int(rng.poisson(mean)), int(round(price * pm))))

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    p_df = pd.DataFrame(products, columns=["product_id", "name", "pack_size", "unit", "cost", "current_price", "stock"])
    s_df = pd.DataFrame(sales_rows, columns=["date", "product_id", "units_sold", "price"])
    c_df = pd.DataFrame(comp_rows, columns=["competitor", "product_name", "pack_size", "unit", "price", "date"])
    p_df.to_csv(data_dir / "my_products.csv", index=False)
    s_df.to_csv(data_dir / "my_sales.csv", index=False)
    c_df.to_csv(data_dir / "competitor_prices.csv", index=False)
    return p_df, s_df, c_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create synthetic DEMO data for PriceWise.")
    parser.add_argument("--today", help="Last sales date, YYYY-MM-DD (default: today)")
    args = parser.parse_args()
    p, s, c = generate(today=date.fromisoformat(args.today) if args.today else None)
    print(f"Wrote DEMO data to {DATA_DIR}: {len(p)} products, {len(s)} sales rows, {len(c)} competitor prices.")
