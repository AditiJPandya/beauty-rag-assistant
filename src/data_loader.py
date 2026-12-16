"""Load and validate data/products.json.

Every later step (chunking, search, answering) reads products through this
module, so bad data is caught in one place, early.
"""
import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "products.json"

REQUIRED_FIELDS = [
    "id", "name", "category", "price", "currency",
    "ingredients", "how_to_use", "claims", "faqs", "source_url",
]


def validate_products(products):
    """Return a list of problems (empty list = data is valid)."""
    problems = []
    seen_ids, seen_names = set(), set()

    for i, p in enumerate(products):
        label = p.get("id", f"#{i}")

        for field in REQUIRED_FIELDS:
            if field not in p:
                problems.append(f"{label}: missing field '{field}'")
        if any(f not in p for f in REQUIRED_FIELDS):
            continue

        if p["id"] in seen_ids:
            problems.append(f"{label}: duplicate id")
        seen_ids.add(p["id"])
        if p["name"] in seen_names:
            problems.append(f"{label}: duplicate name")
        seen_names.add(p["name"])

        if not isinstance(p["price"], (int, float)) or p["price"] <= 0:
            problems.append(f"{label}: price must be a positive number")
        if not p["ingredients"]:
            problems.append(f"{label}: ingredients list is empty")
        if not p["how_to_use"].strip():
            problems.append(f"{label}: how_to_use is empty")
        if not p["claims"]:
            problems.append(f"{label}: claims list is empty")
        if not str(p["source_url"]).startswith("http"):
            problems.append(f"{label}: source_url must start with http")
        if "EXAMPLE" in p["id"] or "FAKE" in p["name"]:
            problems.append(f"{label}: looks like the template example")
        for j, faq in enumerate(p["faqs"]):
            if not faq.get("question") or not faq.get("answer"):
                problems.append(f"{label}: faq {j} needs question and answer")

    return problems


def load_products(path=DEFAULT_PATH):
    """Read the JSON file, validate it, return the list of products."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    products = data["products"]
    problems = validate_products(products)
    if problems:
        raise ValueError("Invalid product data:\n" + "\n".join(problems))
    return products


if __name__ == "__main__":
    items = load_products()
    cats = {}
    for p in items:
        cats[p["category"]] = cats.get(p["category"], 0) + 1
    print(f"OK: {len(items)} products valid")
    for c, n in sorted(cats.items()):
        print(f"  {c}: {n}")
    print("FAQs total:", sum(len(p["faqs"]) for p in items))
