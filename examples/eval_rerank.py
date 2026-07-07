"""
Measure the reranker's effect with a metric that can actually see the problem.

Lesson from the first attempt: a category-only metric returned 1.00 everywhere
because the retriever already returns the right category. The real failures are
at the ATTRIBUTE level (e.g. a query for stainless steel returning carbon steel).
So here each query specifies an attribute the correct results must contain, and
we measure precision@k on that attribute, before vs after reranking.

Run:
    python examples/eval_rerank.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structllm import rag


# (query, category, attribute_field, required_value)
QUERIES = [
    ("stainless steel valve I can control electrically",
     "ball_valve", "body_material", "316SS"),
    ("electric pump made of stainless steel",
     "industrial_pump", "material", "316SS"),
    ("manual brass valve for a small pipe",
     "ball_valve", "body_material", "brass"),
    ("PTFE hose for very high pressure",
     "hydraulic_hose", "material", "PTFE"),
    ("a diesel-driven pump",
     "industrial_pump", "drive", "diesel"),
    ("high precision P4 bearing",
     "bearing", "precision_class", "P4"),
]

CANDIDATES = 20
FINAL = 5


def precision_on_attr(items, field, value):
    """Fraction of results whose attribute[field] == value."""
    if not items:
        return 0.0
    correct = sum(1 for doc, _ in items
                  if doc["attributes"].get(field) == value)
    return correct / len(items)


def main():
    products = rag.load_products("data/synthetic/products.jsonl")
    print(f"Loaded {len(products)} products.\n")

    retriever = rag.DenseRetriever()
    retriever.index(products)
    reranker = rag.Reranker()

    before_scores, after_scores = [], []

    for query, cat, field, value in QUERIES:
        candidates = retriever.search(query, k=CANDIDATES)
        before = candidates[:FINAL]
        after = reranker.rerank(query, candidates, top_k=FINAL)

        p_before = precision_on_attr(before, field, value)
        p_after = precision_on_attr(after, field, value)
        before_scores.append(p_before)
        after_scores.append(p_after)

        arrow = "=" if p_after == p_before else ("up" if p_after > p_before else "DOWN")
        print(f"[{arrow:4}] before={p_before:.2f}  after={p_after:.2f}  "
              f"(need {field}={value})  {query}")

    avg_before = sum(before_scores) / len(before_scores)
    avg_after = sum(after_scores) / len(after_scores)

    print("\n" + "-" * 60)
    print(f"AVERAGE precision@{FINAL}  before rerank: {avg_before:.3f}")
    print(f"AVERAGE precision@{FINAL}  after  rerank: {avg_after:.3f}")
    verdict = ("reranker HELPED" if avg_after > avg_before else
               "reranker HURT" if avg_after < avg_before else
               "no change")
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()