import hashlib
import math

import pytest

from src.chunking import make_chunks
from src.data_loader import load_products
from src.retrieval import (BM25Retriever, EmbeddingRetriever, HybridRetriever,
                           rrf_merge, tokenize, build_retrievers)


# ---------- chunking ----------
def test_chunks_cover_every_product_and_keep_source():
    products = load_products()
    chunks = make_chunks(products)
    assert {c["product_id"] for c in chunks} == {p["id"] for p in products}
    assert all(c["source_url"].startswith("https://") for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)  # ids unique


def test_every_chunk_text_names_its_product():
    for c in make_chunks(load_products()):
        assert c["product_name"] in c["text"]


def test_one_faq_chunk_per_faq():
    products = load_products()
    n_faq = sum(len(p["faqs"]) for p in products)
    assert sum(c["field"] == "faq" for c in make_chunks(products)) == n_faq


# ---------- tokenizer ----------
def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("Can I use the Retinol?") == ["retinol"]


# ---------- BM25 ----------
@pytest.fixture(scope="module")
def chunks():
    return make_chunks(load_products())


def test_bm25_finds_exact_ingredient_word(chunks):
    top = BM25Retriever(chunks).search("zinc oxide", k=3)
    assert top and "Sunscreen" in top[0]["text"]


def test_bm25_returns_nothing_for_unknown_words(chunks):
    assert BM25Retriever(chunks).search("xylophone quasar", k=3) == []


def test_bm25_empty_query(chunks):
    assert BM25Retriever(chunks).search("the a of", k=3) == []


# ---------- RRF (pure maths, no models) ----------
def _item(cid):
    return {"chunk_id": cid, "text": cid}


def test_rrf_item_in_both_lists_beats_item_in_one():
    a = [_item("x"), _item("y")]
    b = [_item("z"), _item("y")]
    merged = rrf_merge([a, b], k=3)
    assert merged[0]["chunk_id"] == "y"


def test_rrf_score_formula():
    merged = rrf_merge([[_item("x")], [_item("x")]], k=1, rrf_k=60)
    assert merged[0]["score"] == pytest.approx(2 / 61)


# ---------- Chroma + hybrid with a fake embedder (no model download) ----------
def fake_embed(texts, dim=128):
    out = []
    for t in texts:
        v = [0.0] * dim
        for w in tokenize(t):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def test_embedding_retriever_with_fake_embedder(chunks):
    r = EmbeddingRetriever(chunks, embed_fn=fake_embed, collection="t_fake")
    top = r.search("zinc oxide sunscreen", k=3)
    assert len(top) == 3
    assert top[0]["score"] >= top[1]["score"] >= top[2]["score"]


def test_hybrid_returns_k_unique_results(chunks):
    rs = build_retrievers(chunks, embed_fn=fake_embed)
    hits = rs["hybrid"].search("retinol pregnancy", k=5)
    ids = [h["chunk_id"] for h in hits]
    assert len(ids) == 5 and len(set(ids)) == 5


# ---------- real model (skipped if not installed) ----------
def test_real_embedding_model_matches_meaning(chunks):
    rs = build_retrievers(chunks)
    # no shared keywords with the answer text, only shared meaning
    hits = rs["embedding"].search("which cream is good for greasy skin", k=5)
    assert any(h["product_id"] in ("KS-011", "KS-018", "KS-004") for h in hits)
