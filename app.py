"""
structllm-advisory web application.

A small Flask server that puts a question box in front of the real pipeline.
You type a question about the products, the server runs retrieval + local LLM +
judge, and returns the answer, the retrieved products, and the verdict.

Run:
    python app.py
Then open http://localhost:5000 in a browser.

Needs:
    - Ollama running locally (qwen3:1.7b pulled)
    - data/real/products.jsonl produced by structllm.adapters
"""
from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, request, jsonify, render_template

# Make the package importable when running from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from structllm import rag, llm, judge

app = Flask(__name__)

# ---- Load products and build the index once, at startup ----
DATA_PATH = "data/real/products.jsonl"
SYSTEM = (
    "You are a precise skincare product assistant. Answer only from the "
    "provided product records. Each record has a brand, product name, rating "
    "(out of 5), number of reviews, and price in USD. Do not invent products, "
    "prices, or ratings. Be concise and clear."
)

print("Loading products and building the retrieval index...")
PRODUCTS = rag.load_products(DATA_PATH)
RETRIEVER = rag.DenseRetriever()
RETRIEVER.index(PRODUCTS)
print(f"Ready. {len(PRODUCTS)} products indexed.")


def format_context(hits):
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


@app.route("/")
def home():
    brands = sorted({p["brand"] for p in PRODUCTS})
    return render_template("index.html",
                           product_count=len(PRODUCTS),
                           brands=brands)


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "empty query"}), 400

    if not llm.is_available():
        return jsonify({
            "error": "Ollama is not reachable. Start it and pull qwen3:1.7b."
        }), 503

    # 1. Retrieve
    hits = RETRIEVER.search(query, k=6)
    context_docs = [doc for doc, _ in hits]
    retrieved = [{
        "name": d["attributes"].get("product_name"),
        "brand": d["brand"],
        "category": d["attributes"].get("subcategory", d["category"]),
        "rating": d["attributes"].get("rating"),
        "reviews": d["attributes"].get("reviews", 0),
        "price": d["list_price_eur"],
    } for d in context_docs]

    # 2. Generate
    context = format_context(hits)
    prompt = (f"Product records:\n{context}\n\n"
              f"Question: {query}\n\nAnswer using only the records above.")
    try:
        answer = llm.generate(prompt, system=SYSTEM)
    except llm.OllamaError as e:
        return jsonify({"error": str(e)}), 503

    # 3. Judge
    verdict = judge.judge(answer, context_docs, expect_json=False)

    return jsonify({
        "query": query,
        "answer": answer,
        "retrieved": retrieved,
        "verdict": {
            "passed": verdict.format_ok and verdict.consistent,
            "consistent": verdict.consistent,
            "format_ok": verdict.format_ok,
            "problems": verdict.problems,
        },
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
