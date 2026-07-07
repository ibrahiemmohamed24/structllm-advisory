"""
Run the full pipeline on the real Sephora product data.

Loads the converted real records (data/real/products.jsonl), builds the
retrieval + LLM + judge pipeline, and asks brand-comparison questions across
the three brands. This is the system running on real products with real
customer ratings, not synthetic data.

Prereqs:
  - Ollama running locally with qwen3:1.7b pulled
  - data/real/products.jsonl produced by structllm.adapters

Run:
    python examples/real_data_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structllm import rag, llm, judge


SYSTEM = (
    "You are a precise skincare product assistant. Answer only from the "
    "provided product records. Each record has a brand, product name, rating "
    "(out of 5), number of reviews, and price in USD. Do not invent products, "
    "prices, or ratings. Be concise."
)


def build_context(hits):
    lines = []
    for doc, score in hits:
        a = doc["attributes"]
        lines.append(
            f"- {a.get('product_name')} | brand={doc['brand']} "
            f"| category={a.get('subcategory', doc['category'])} "
            f"| rating={a.get('rating', 'NA')} ({a.get('reviews', 0)} reviews) "
            f"| price=${doc['list_price_eur']}"
        )
    return "\n".join(lines)


def main():
    products = rag.load_products("data/real/products.jsonl")
    print(f"Loaded {len(products)} real products.")
    print("Building retrieval index...\n")

    retriever = rag.DenseRetriever()
    retriever.index(products)

    if not llm.is_available():
        print("Ollama is not reachable. Start it and try again.")
        return

    queries = [
        "What is a good gentle cleanser, and which brand offers the best rated one?",
        "I want an affordable vitamin C or brightening serum. What are my options?",
        "Compare a highly rated moisturizer from each brand by price and rating.",
    ]

    for q in queries:
        print("=" * 72)
        print(f"QUERY: {q}\n")

        hits = retriever.search(q, k=6)
        context_docs = [doc for doc, _ in hits]
        context = build_context(hits)

        prompt = (f"Product records:\n{context}\n\n"
                  f"Question: {q}\n\nAnswer using only the records above.")
        answer = llm.generate(prompt, system=SYSTEM)

        print("RETRIEVED:")
        print(context)
        print("\nANSWER:")
        print(answer)

        v = judge.judge(answer, context_docs, expect_json=False)
        # Grounding check uses PRD-style IDs; real IDs differ, so we report the
        # consistency/format checks and note grounding is ID-scheme dependent.
        print(f"\nJUDGE (format/consistency): "
              f"{'ok' if v.format_ok and v.consistent else 'issues'}")
        for p in v.problems:
            print(f"  - {p}")
        print()


if __name__ == "__main__":
    main()
