"""
Two-stage retrieval: a fast dense retriever fetches a wide candidate set, then a
slower cross-encoder reranker reorders the top candidates for precision.

This mirrors the RETRIEVER -> RERANKER stages of a production RAG pipeline. The
output shows the ranking before and after reranking so the effect is visible.

Run:
    python examples/rerank_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structllm import rag


def show(title, items):
    print(f"\n  {title}")
    for rank, (doc, score) in enumerate(items, 1):
        attrs = ", ".join(f"{k}={v}" for k, v in doc["attributes"].items())
        print(f"    {rank}. [{score:.3f}] {doc['product_id']} | {doc['category']} "
              f"| {attrs} | price={doc['list_price_eur']}")


def main():
    products = rag.load_products("data/synthetic/products.jsonl")
    print(f"Loaded {len(products)} products.")

    print("\nBuilding dense index...")
    retriever = rag.DenseRetriever()
    retriever.index(products)

    reranker = rag.Reranker()  # downloads a small model on first run

    queries = [
        "an affordable hose that handles extreme pressure",
        "precision bearing for a high-speed spindle",
        "stainless steel valve I can control electrically",
    ]

    CANDIDATES = 20   # retriever fetches this many
    FINAL = 5         # reranker keeps this many

    for q in queries:
        print("\n" + "=" * 70)
        print(f"QUERY: {q}")

        # Stage 1: wide, fast retrieval
        candidates = retriever.search(q, k=CANDIDATES)
        show(f"BEFORE rerank (top {FINAL} of {CANDIDATES} retrieved)",
             candidates[:FINAL])

        # Stage 2: precise reranking of the candidate set
        reranked = reranker.rerank(q, candidates, top_k=FINAL)
        show(f"AFTER rerank (top {FINAL})", reranked)


if __name__ == "__main__":
    main()
