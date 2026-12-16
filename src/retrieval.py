"""Three ways to find passages for a question.

keyword   - BM25: scores passages by shared words (rare words count more)
embedding - Chroma: scores passages by closeness of meaning (vectors)
hybrid    - merges both rankings with Reciprocal Rank Fusion (RRF)

Every search returns a list of dicts: the chunk's fields plus a "score".
Scores from different methods are NOT comparable with each other.
"""
import re

from rank_bm25 import BM25Okapi

# Small stop-word list: words that appear everywhere and carry no meaning for
# matching. Without it BM25 would be pulled around by "the", "can", "i".
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "be", "can", "could", "do", "does",
    "i", "me", "my", "it", "its", "this", "that", "of", "to", "in", "on", "for",
    "and", "or", "with", "how", "what", "should", "will", "you", "your", "use",
    "used", "using", "if", "at", "as", "by", "from",
}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def _with_score(chunk, score):
    out = dict(chunk)
    out["score"] = float(score)
    return out


class BM25Retriever:
    name = "keyword"

    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, k=5):
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        # score 0 means no shared word at all: not a real match
        return [_with_score(self.chunks[i], scores[i]) for i in order if scores[i] > 0]


def default_embedder(model_name="all-MiniLM-L6-v2"):
    """Return a function: list[str] -> list[list[float]] (unit-length vectors)."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)

        def embed(texts):
            return model.encode(list(texts), normalize_embeddings=True).tolist()
        return embed
    except ImportError:
        # On this machine a Windows policy blocks scikit-learn's DLL, which the
        # sentence_transformers package imports at start-up. The model itself is
        # BERT + mean pooling + normalise, so do those three steps by hand.
        return _transformers_embedder(model_name)


def _transformers_embedder(model_name):
    import torch
    from transformers import AutoModel, AutoTokenizer

    repo = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).eval()

    def embed(texts, batch_size=32):
        texts, out = list(texts), []
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                      max_length=256, return_tensors="pt")
            with torch.no_grad():
                hidden = model(**enc).last_hidden_state          # (batch, tokens, 384)
            mask = enc["attention_mask"].unsqueeze(-1).float()   # ignore padding tokens
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # mean pooling
            pooled = torch.nn.functional.normalize(pooled, dim=1)          # unit length
            out.extend(pooled.tolist())
        return out
    return embed


class EmbeddingRetriever:
    name = "embedding"

    def __init__(self, chunks, embed_fn=None, persist_dir=None, collection="kiruva_chunks"):
        import chromadb
        self.chunks = {c["chunk_id"]: c for c in chunks}
        self.embed = embed_fn or default_embedder()
        client = (chromadb.PersistentClient(path=str(persist_dir)) if persist_dir
                  else chromadb.EphemeralClient())
        # rebuild from scratch every time so the index can never be stale
        try:
            client.delete_collection(collection)
        except Exception:
            pass
        self.col = client.create_collection(collection, metadata={"hnsw:space": "cosine"})
        self.col.add(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=self.embed([c["text"] for c in chunks]),
        )

    def search(self, query, k=5):
        res = self.col.query(query_embeddings=self.embed([query]), n_results=k)
        ids, dists = res["ids"][0], res["distances"][0]
        # cosine distance -> similarity (1 = same direction)
        return [_with_score(self.chunks[i], 1 - d) for i, d in zip(ids, dists)]


def rrf_merge(ranked_lists, k=5, rrf_k=60):
    """Reciprocal Rank Fusion.

    Each list votes for its items: score += 1 / (rrf_k + rank), rank starting at 1.
    Uses rank only, so BM25 and cosine scales never need to be reconciled.
    """
    scores, seen = {}, {}
    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            seen.setdefault(cid, item)
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    return [_with_score(seen[cid], scores[cid]) for cid in top]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, keyword, embedding, depth=20):
        self.keyword, self.embedding, self.depth = keyword, embedding, depth

    def search(self, query, k=5):
        return rrf_merge(
            [self.keyword.search(query, self.depth), self.embedding.search(query, self.depth)],
            k=k,
        )


def build_retrievers(chunks, embed_fn=None, persist_dir=None):
    kw = BM25Retriever(chunks)
    emb = EmbeddingRetriever(chunks, embed_fn=embed_fn, persist_dir=persist_dir)
    return {"keyword": kw, "embedding": emb, "hybrid": HybridRetriever(kw, emb)}
