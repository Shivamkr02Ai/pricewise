import math

import pytest

from core.position import market_stats
from core.recommend import KEEP, LOWER, RAISE, recommend_product
from core.simulator import simulate


def rec(price, cost, comp_unit_prices, recent, prev, stock=500, min_margin=0.15, size=1, unit="kg"):
    stats = market_stats(price / size, comp_unit_prices) if comp_unit_prices else None
    return recommend_product(price, cost, size, unit, stock, stats, recent, prev, min_margin)


def test_raise_when_cheaper_than_market_and_selling_well():
    r = rec(100, 70, [120, 125, 130], recent=50, prev=40)
    assert r["action"] == RAISE
    assert 100 < r["recommended_price"] <= 125     # towards, never above, the market middle
    assert r["monthly_profit_change"] > 0
    assert "money on the table" in r["reason"]


def test_lower_when_overpriced_and_sales_falling():
    r = rec(150, 90, [100, 105, 110], recent=20, prev=40)
    assert r["action"] == LOWER
    assert r["recommended_price"] < 150


def test_keep_near_market_middle():
    r = rec(100, 60, [95, 100, 105], recent=40, prev=40)
    assert r["action"] == KEEP and r["recommended_price"] == 100


def test_premium_product_is_not_discounted():
    r = rec(130, 80, [95, 100, 105], recent=50, prev=40)
    assert r["action"] == KEEP
    assert "do not compete on price" in r["reason"].lower()


def test_low_stock_with_strong_demand_raises_slightly():
    r = rec(100, 70, [98, 100, 102], recent=90, prev=80, stock=10)
    assert r["action"] == RAISE and r["recommended_price"] == 104


def test_no_market_data_keeps_price():
    r = rec(100, 60, [], recent=40, prev=40)
    assert r["action"] == KEEP
    assert "not enough market data" in r["reason"].lower()


def test_out_of_stock_keeps_price():
    r = rec(100, 70, [120, 125, 130], recent=50, prev=40, stock=0)
    assert r["action"] == KEEP


def test_guardrail_stops_a_discount_below_cost_plus_margin():
    # market is at ~85 but cost 100 and a 15% margin means 115 is the floor
    r = rec(120, 100, [80, 85, 90], recent=10, prev=40, min_margin=0.15)
    assert r["recommended_price"] >= 115
    assert r["guardrail_applied"] is True
    assert "minimum margin" in r["reason"]


def test_price_below_floor_is_lifted_to_the_floor():
    r = rec(105, 100, [], recent=10, prev=10, min_margin=0.15)
    assert r["recommended_price"] == 115 and r["action"] == RAISE


@pytest.mark.parametrize("min_margin", [0.0, 0.1, 0.25, 0.5])
@pytest.mark.parametrize("comps", [[], [50, 55, 60], [100, 105, 110], [300, 310, 320]])
@pytest.mark.parametrize("sales", [(0, 0), (10, 40), (60, 20)])
def test_never_below_cost_plus_minimum_margin(min_margin, comps, sales):
    r = rec(120, 100, comps, recent=sales[0], prev=sales[1], min_margin=min_margin)
    assert r["recommended_price"] >= math.ceil(100 * (1 + min_margin) - 1e-9)
    assert r["recommended_price"] > 100


def test_unit_price_used_for_pack_sizes():
    # my pack is 500 g at Rs 60 (Rs 120/kg); competitors at Rs 160-170/kg
    stats = market_stats(120, [160, 165, 170])
    r = recommend_product(60, 40, 500, "g", 100, stats, 50, 40, 0.15)
    assert r["action"] == RAISE
    assert r["recommended_price"] <= 82.5 + 1   # never above the market middle for a 500 g pack


def test_simulator_clamps_at_guardrail():
    sim = simulate(price=100, cost=90, units=100, change_pct=-20, elasticity=-1.2, min_margin=0.15)
    assert sim["clamped"] is True
    assert sim["new_price"] == 104          # ceil(90 * 1.15) = 104 (103.5 rounded up)


def test_simulator_normal_drop_changes_units_and_profit():
    sim = simulate(price=100, cost=50, units=100, change_pct=-5, elasticity=-1.5, min_margin=0.15)
    assert not sim["clamped"]
    assert sim["new_price"] == 95
    assert sim["new_units"] > 100
    assert sim["new_margin_pct"] < sim["old_margin_pct"]
