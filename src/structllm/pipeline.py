"""
structllm.pipeline

The full RAG pipeline, wiring every component into one flow:

    query
      -> retriever   (find relevant products)
      -> context     (format retrieved records for the model)
      -> LLM         (generate a grounded answer via local Ollama)
      -> judge       (verify the answer is grounded and consistent)
      -> Result

Each stage is a component built and tested on its own elsewhere in the package.
This module only orchestrates them.
"""
from __future__ import annotations

from dataclasses import dataclass

from structllm import rag, llm, judge


SYSTEM = (
    "You are a precise assistant for a B2B structured-data platform. "
    "Answer only from the provided product records. Do not invent product IDs, "
    "prices, or attributes. If the records do not contain the answer, say so."
)


@dataclass
class Result:
    query: str
    answer: str
    context_docs: list
    verdict: judge.Verdict


class Pipeline:
    def __init__(self, products: list[dict], model: str = llm.DEFAULT_MODEL,
                 k: int = 5):
        self.retriever = rag.DenseRetriever()
        self.retriever.index(products)
        self.model = model
        self.k = k

    def _build_prompt(self, query: str, hits: list) -> str:
        context = rag.build_context(hits)
        return (
            f"Product records:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer using only the records above."
        )

    def run(self, query: str, expect_json: bool = False) -> Result:
        hits = self.retriever.search(query, k=self.k)
        context_docs = [doc for doc, _ in hits]

        prompt = self._build_prompt(query, hits)
        answer = llm.generate(prompt, system=SYSTEM, model=self.model)

        verdict = judge.judge(answer, context_docs, expect_json=expect_json)
        return Result(query=query, answer=answer,
                      context_docs=context_docs, verdict=verdict)


def _demo() -> None:
    if not llm.is_available():
        print("Ollama is not reachable. Start it and try again.")
        return

    products = rag.load_products("data/synthetic/products.jsonl")
    print(f"Loaded {len(products)} products. Building pipeline...\n")
    pipe = Pipeline(products)

    queries = [
        "Which stainless steel electric ball valves are available, and their prices?",
        "Recommend an affordable hydraulic hose that handles high pressure.",
    ]

    for q in queries:
        print("=" * 70)
        print(f"QUERY: {q}\n")
        result = pipe.run(q)
        print("ANSWER:")
        print(result.answer)
        print(f"\nJUDGE: {'PASS' if result.verdict.passed else 'FAIL'} "
              f"(score={result.verdict.score:.2f})")
        for p in result.verdict.problems:
            print(f"  - {p}")
        print()


if __name__ == "__main__":
    _demo()
