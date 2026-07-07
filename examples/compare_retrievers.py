"""
Compare lexical retrieval (TF-IDF) against semantic retrieval (dense embeddings)
on the same queries, side by side.

The point: lexical search matches words, semantic search matches meaning.
On keyword-style queries they perform similarly. On descriptive, natural-language
queries the dense retriever should win, because it understands intent words like
"durable", "cheap", or "high pressure" that never appear verbatim in the records.

Run:
    python examples/compare_retrievers.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structllm import rag


def show(title, hits):
    print(f"\n  {title}")
    if not hits:
        print("    (no results)")
        return
    for doc, score in hits:
        attrs = ", ".join(f"{k}={v}" for k, v in doc["attributes"].items())
        print(f"    [{score:.3f}] {doc['product_id']} | {doc['category']} | "
              f"{attrs} | price={doc['list_price_eur']} | stock={doc['stock_qty']}")


def main():
    products = rag.load_products("data/synthetic/products.jsonl")
    print(f"Loaded {len(products)} products.")

    print("\nBuilding TF-IDF index (lexical)...")
    lexical = rag.TfidfRetriever()
    lexical.index(products)

    print("Building dense index (semantic)... first run downloads a small model.")
    dense = rag.DenseRetriever()
    dense.index(products)

    queries = [
        "316SS electric ball valve high pressure",          # keyword-style
        "something durable for very high pressure use",     # descriptive
        "an affordable hose that handles extreme pressure", # intent words
        "precision bearing for a high-speed spindle",       # paraphrase
    ]

    for q in queries:
        print("\n" + "=" * 70)
        print(f"QUERY: {q}")
        show("LEXICAL (TF-IDF)", lexical.search(q, k=3))
        show("SEMANTIC (dense)", dense.search(q, k=3))


if __name__ == "__main__":
    main()
