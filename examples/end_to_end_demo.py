"""
examples/end_to_end_demo.py
===========================

A self-contained, GPU-free demonstration of the whole value proposition:
retrieval-grounded answering over structured records, plus an honest score.

This is the "show me it works" script. It:
  1. generates a small dataset,
  2. indexes it with the CPU retriever,
  3. answers a few realistic structured-data questions by grounding in retrieved
     records,
  4. builds an eval set and scores the deterministic baseline.

Run:
    python examples/end_to_end_demo.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from structllm import data_gen, build_instructions, rag, evaluate  # noqa: E402


def section(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    synth = tmp / "synthetic"
    proc = tmp / "processed"

    section("1. Generate synthetic structured B2B data")
    manifest = data_gen.build(str(synth), n_products=800, n_tx=4000, seed=42)
    print(json.dumps(manifest["counts"], indent=2))

    section("2. Index products with the CPU retriever (no GPU, no training)")
    docs = rag.load_products(str(synth / "products.jsonl"))
    retriever = rag.TfidfRetriever()
    retriever.index(docs)
    print(f"Indexed {len(docs)} product records.")

    section("3. Answer realistic queries by grounding in retrieved records")
    queries = [
        "stainless steel electric ball valve high pressure",
        "PTFE hydraulic hose rated 700 bar",
        "tapered roller bearing 40mm bore high precision",
    ]
    for q in queries:
        hits = retriever.search(q, k=3)
        print(f"\nQ: {q}")
        for doc, score in hits:
            attrs = ", ".join(f"{k}={v}" for k, v in doc["attributes"].items())
            print(f"   [{score:.3f}] {doc['product_id']} | {doc['category']} "
                  f"| {attrs} | {doc['list_price_eur']} EUR "
                  f"| stock={doc['stock_qty']}")

    section("4. Build an eval set and score the baseline honestly")
    build_instructions.build(str(synth), str(proc), per_task=200)
    rows = evaluate.load_split(str(proc), "test")
    report = evaluate.evaluate(rows, evaluate.baseline_predict)
    print(json.dumps(report, indent=2))

    section("Done")
    print("Everything above ran on CPU, in seconds, with no training and no API "
          "calls.\nThat is the baseline a fine-tuned model has to beat before it "
          "earns its cost.")


if __name__ == "__main__":
    main()
