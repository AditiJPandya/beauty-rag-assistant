"""Try the three searches from the command line.

    python -m src.demo_retrieval "can I use retinol with the AHA serum"
"""
import sys
from pathlib import Path

from src.chunking import make_chunks
from src.data_loader import load_products
from src.retrieval import build_retrievers

ROOT = Path(__file__).resolve().parent.parent


def main():
    query = " ".join(sys.argv[1:]) or "can I use retinol with the AHA serum"
    chunks = make_chunks(load_products())
    print(f"{len(chunks)} chunks. Query: {query!r}\n(first run downloads the embedding model)\n")
    retrievers = build_retrievers(chunks, persist_dir=ROOT / "chroma_db")
    for name, r in retrievers.items():
        print(f"== {name} ==")
        for hit in r.search(query, k=3):
            print(f"  {hit['score']:.3f}  {hit['chunk_id']:<14} {hit['text'][:90]}")
        print()


if __name__ == "__main__":
    main()
