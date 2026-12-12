import io
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.data_io import DataError, clean_competitors, clean_products, clean_sales, load_demo_data, read_csv_safely
from core.elasticity import estimate_elasticity
from core.pipeline import run_analysis
from generate_sample_data import generate


def test_missing_column_gives_friendly_error():
    with pytest.raises(DataError, match="missing column"):
        clean_products(pd.DataFrame({"product_id": [1], "name": ["x"]}))


def test_empty_file_gives_friendly_error():
    with pytest.raises(DataError):
        clean_products(pd.DataFrame())
    with pytest.raises(DataError, match="no data rows"):
        clean_sales(pd.DataFrame(columns=["date", "product_id", "units_sold", "price"]))


def test_bad_product_rows_are_dropped_with_warnings():
    raw = pd.DataFrame({
        "product_id": ["A", "A", "B", "C", "D"],
        "name": ["Rice", "Rice dup", "Oil", "Salt", "Sugar"],
        "pack_size": [1, 1, 1, 1, 0],
        "unit": ["kg", "kg", "bucket", "kg", "kg"],
        "cost": [50, 50, 80, 20, 30],
        "current_price": [60, 60, 100, -5, 40],
        "stock": [10, 10, 5, 5, 5],
    })
    clean, notes = clean_products(raw)
    assert clean["product_id"].tolist() == ["A"]     # dup, bad unit, negative price, zero size removed
    assert notes


def test_all_rows_invalid_raises():
    raw = pd.DataFrame({"product_id": ["A"], "name": ["x"], "pack_size": [1], "unit": ["kg"],
                        "cost": [0], "current_price": [10], "stock": [1]})
    with pytest.raises(DataError):
        clean_products(raw)


def test_elasticity_needs_enough_data():
    assert estimate_elasticity(pd.DataFrame({"price": [1, 2], "units_sold": [5, 4]})) is None
    price = np.array([95, 100, 105] * 5, dtype=float)
    units = 100 * (price / 100) ** -1.5
    est = estimate_elasticity(pd.DataFrame({"price": price, "units_sold": units}))
    assert est == pytest.approx(-1.5, abs=0.05)


def test_full_pipeline_on_demo_data(tmp_path):
    generate(tmp_path, today=date(2026, 12, 12))
    raw = load_demo_data(tmp_path)
    products, _ = clean_products(raw[0])
    sales, _ = clean_sales(raw[1])
    comps, _ = clean_competitors(raw[2])
    for min_margin in (0.0, 0.15, 0.30):
        res = run_analysis(products, sales, comps, min_margin)["results"]
        assert len(res) == len(products)
        floors = (res["cost"] * (1 + min_margin)).apply(lambda x: math.ceil(x - 1e-9))
        assert (res["recommended_price"] >= floors).all()
        assert (res["recommended_price"] > res["cost"]).all()
        assert res["reason"].str.len().gt(10).all()
        assert set(res["action"]) <= {"RAISE", "LOWER", "KEEP"}
    res = run_analysis(products, sales, comps, 0.15)["results"].set_index("product_id")
    assert res.loc["P24", "position_label"] == "No market data"   # nobody else sells it
    assert res.loc["P01", "action"] == "RAISE"                     # cheap and selling well
    assert res.loc["P05", "action"] == "LOWER"                     # expensive and falling
    assert res.loc["P23", "recommended_price"] >= 140              # loss maker lifted to the floor
    assert res.loc["P14", "units_30d"] == 0                        # zero-sales product handled


def test_unreadable_uploads_give_friendly_errors():
    with pytest.raises(DataError, match="empty"):
        read_csv_safely(io.BytesIO(b""), "products")
    with pytest.raises(DataError):
        read_csv_safely(io.BytesIO(b'a,b\n"unclosed,1\n1,2,3,4,5\n'), "products")
    ok = read_csv_safely(io.BytesIO("name,price\nChai,10\n".encode("utf-8-sig")), "products")
    assert list(ok.columns) == ["name", "price"]
