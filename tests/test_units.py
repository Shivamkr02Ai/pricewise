import pytest

from core.units import normalize_unit, parse_pack_size, strip_size_from_name, to_base, unit_price


def test_grams_convert_to_kg():
    assert to_base(500, "g") == (0.5, "kg")
    assert to_base(1, "kg") == (1.0, "kg")
    assert to_base(250, "ml") == (0.25, "l")
    assert to_base(6, "pcs") == (6.0, "pcs")


def test_500g_and_1kg_compare_fairly_by_unit_price():
    small = unit_price(60, 500, "g")   # Rs 120 per kg
    big = unit_price(110, 1, "kg")     # Rs 110 per kg
    assert small == pytest.approx(120)
    assert big == pytest.approx(110)
    assert big < small                 # the 1 kg pack is cheaper per kg


@pytest.mark.parametrize("bad", [0, -1, "abc", None, float("nan")])
def test_bad_sizes_raise(bad):
    with pytest.raises(ValueError):
        to_base(bad, "kg")


def test_unknown_unit_raises():
    with pytest.raises(ValueError):
        normalize_unit("bucket")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Tata Salt 500 g", (500.0, "g")),
        ("Aashirvaad Atta 1kg", (1.0, "kg")),
        ("Fortune Oil 2 L", (2.0, "l")),
        ("Dettol 250ml", (250.0, "ml")),
        ("Soap pack 6 pcs", (6.0, "pcs")),
        ("Rice 1.5 Kgs", (1.5, "kg")),
        ("Milk 1 litre", (1.0, "l")),
    ],
)
def test_parse_pack_size(text, expected):
    assert parse_pack_size(text) == expected


def test_parse_pack_size_returns_none_when_missing():
    assert parse_pack_size("Basmati Rice") is None
    assert parse_pack_size("2 lemons") is None


def test_strip_size_from_name():
    assert strip_size_from_name("BASMATI RICE (1 kg)") == "basmati rice"
    assert strip_size_from_name("Basmati Rice 500g") == "basmati rice"
