"""Turn products into small searchable passages ("chunks").

Each chunk keeps the product name in its text and carries the source URL, so
(a) a search hit always says which product it is about, and
(b) the final answer can cite where the text came from.
"""


def make_chunks(products):
    chunks = []

    def add(p, field, body, suffix=""):
        chunks.append({
            "chunk_id": f"{p['id']}:{field}{suffix}",
            "product_id": p["id"],
            "product_name": p["name"],
            "field": field,
            "text": f"{p['name']} - {field}: {body}",
            "source_url": p["source_url"],
        })

    for p in products:
        add(p, "overview",
            f"{p['name']} is a {p['category']} priced at {p['price']} {p['currency']}.")
        add(p, "ingredients", ", ".join(p["ingredients"]) + ".")
        add(p, "how to use", p["how_to_use"])
        add(p, "claims", "; ".join(p["claims"]) + ".")
        for i, faq in enumerate(p["faqs"]):
            add(p, "faq", f"Q: {faq['question']} A: {faq['answer']}", suffix=str(i))
    return chunks
