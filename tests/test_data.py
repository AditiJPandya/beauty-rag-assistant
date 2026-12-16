import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_products, validate_products


def good():
    return {
        "id": "T-1", "name": "Test", "category": "Serum", "price": 100,
        "currency": "INR", "ingredients": ["Aqua"], "how_to_use": "Apply.",
        "claims": ["c"], "faqs": [{"question": "q", "answer": "a"}],
        "source_url": "https://demo.kiruva.example/products/test",
    }


def test_real_dataset_is_valid_and_right_size():
    products = load_products()
    assert 20 <= len(products) <= 30


def test_valid_product_has_no_problems():
    assert validate_products([good()]) == []


def test_missing_field_is_reported():
    p = good()
    del p["ingredients"]
    assert any("missing field 'ingredients'" in m for m in validate_products([p]))


def test_duplicate_id_is_reported():
    assert any("duplicate id" in m for m in validate_products([good(), good()]))


def test_bad_price_and_url_are_reported():
    p = good()
    p["price"] = 0
    p["source_url"] = "nope"
    msgs = validate_products([p])
    assert any("price" in m for m in msgs)
    assert any("source_url" in m for m in msgs)


def test_template_example_is_rejected():
    p = good()
    p["id"] = "EXAMPLE-000"
    assert any("template example" in m for m in validate_products([p]))


def test_all_source_urls_are_fictional_domain():
    # Guard: demo data must never point at a real brand's site.
    for p in load_products():
        assert p["source_url"].startswith("https://demo.kiruva.example/")
