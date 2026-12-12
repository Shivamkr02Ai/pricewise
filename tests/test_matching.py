import pandas as pd

from core.matching import match_products, prepare_competitors


def _comps(rows):
    return pd.DataFrame(rows, columns=["competitor", "product_name", "pack_size", "unit", "price", "date"])


def _mine(name, size, unit):
    return pd.DataFrame([{"product_id": "A", "name": name, "pack_size": size, "unit": unit}])


def test_same_product_with_different_names_and_sizes_matches():
    comps = _comps([
        ["X", "BASMATI RICE 500 g", 500, "g", 60, "2026-12-01"],
        ["Y", "Basmati Rice (1 kg)", 1, "kg", 115, "2026-12-01"],
    ])
    out = match_products(_mine("Basmati Rice", 1, "kg"), prepare_competitors(comps))["A"]
    assert set(out["competitor"]) == {"X", "Y"}
    assert sorted(out["unit_price"].round(2)) == [115.0, 120.0]   # Rs/kg for both packs


def test_refuses_to_match_kg_with_litre():
    comps = _comps([["X", "Sunflower Oil 1 kg", 1, "kg", 150, "2026-12-01"]])
    out = match_products(_mine("Sunflower Oil", 1, "l"), prepare_competitors(comps))["A"]
    assert out.empty


def test_different_products_do_not_match():
    comps = _comps([
        ["X", "Mustard Oil 1 l", 1, "l", 175, "2026-12-01"],
        ["Y", "Moong Dal 1 kg", 1, "kg", 125, "2026-12-01"],
    ])
    out = match_products(_mine("Sunflower Oil", 1, "l"), prepare_competitors(comps))["A"]
    assert out.empty


def test_one_row_per_competitor_closest_pack_wins():
    comps = _comps([
        ["X", "Basmati Rice 500 g", 500, "g", 60, "2026-12-01"],
        ["X", "Basmati Rice 5 kg", 5, "kg", 550, "2026-12-01"],
    ])
    out = match_products(_mine("Basmati Rice", 1, "kg"), prepare_competitors(comps))["A"]
    assert len(out) == 1


def test_bad_competitor_rows_are_skipped_not_crashing():
    comps = _comps([
        ["X", "Basmati Rice", "abc", "kg", 60, "2026-12-01"],
        ["Y", "Basmati Rice", 1, "kg", -5, "2026-12-01"],
        ["Z", "Basmati Rice", 1, "bucket", 50, "2026-12-01"],
    ])
    assert prepare_competitors(comps).empty
    assert match_products(_mine("Basmati Rice", 1, "kg"), prepare_competitors(comps))["A"].empty
