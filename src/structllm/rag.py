"""
structllm.rag


A retrieval engine over the *structured* product corpus. For a budget team
working with tabular data, RAG is usually the highest-ROI move: it grounds the
model in live records without any training, and it is trivial to update (just
re-index). This module ships a dependency-light TF-IDF backend that runs on a
laptop CPU, behind an interface that swaps cleanly to dense embeddings later.

Why TF-IDF first, embeddings later?
  * Structured rows are keyword-dense (IDs, materials, regions). Lexical search
    is a shockingly strong, zero-GPU baseline you should always measure against.
  * You only "earn" the cost of an embedding model + vector DB once you can show
    it beats this baseline on YOUR eval set. Many teams skip this step and pay
    for infrastructure that never moved the metric.

Backends implement `Retriever`. `TfidfRetriever` is pure-numpy-ish (uses the
stdlib + math), so it has no third-party requirement at all.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Protocol


_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def record_to_text(p: dict) -> str:
    attrs = " ".join(f"{k} {v}" for k, v in p.get("attributes", {}).items())
    parts = [
        str(p.get("product_id", "")),
        str(p.get("category", "")),
        attrs,
    ]
    if p.get("brand"):
        parts.append(f"brand {p['brand']}")
    if p.get("list_price_eur") is not None:
        parts.append(f"price {p['list_price_eur']}")
    if p.get("stock_qty") is not None:
        parts.append(f"stock {p['stock_qty']}")
    if p.get("monthly_demand") is not None:
        parts.append(f"demand {p['monthly_demand']}")
    if p.get("supplier_id"):
        parts.append(f"supplier {p['supplier_id']}")
    return " ".join(parts)


class Retriever(Protocol):
    def index(self, docs: list[dict]) -> None: ...
    def search(self, query: str, k: int = 5) -> list[tuple[dict, float]]: ...


class TfidfRetriever:
    """Classic TF-IDF + cosine. No external dependencies."""

    def __init__(self) -> None:
        self.docs: list[dict] = []
        self.doc_tokens: list[Counter] = []
        self.idf: dict[str, float] = {}
        self.doc_norms: list[float] = []

    def index(self, docs: list[dict]) -> None:
        self.docs = docs
        self.doc_tokens = [Counter(tokenize(record_to_text(d))) for d in docs]
        df: Counter = Counter()
        for tokens in self.doc_tokens:
            df.update(tokens.keys())
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items()}
        self.doc_norms = []
        for tokens in self.doc_tokens:
            norm = math.sqrt(sum((tf * self.idf[t]) ** 2
                                 for t, tf in tokens.items()))
            self.doc_norms.append(norm or 1.0)

    def search(self, query: str, k: int = 5) -> list[tuple[dict, float]]:
        q_tokens = Counter(tokenize(query))
        q_vec = {t: tf * self.idf.get(t, 0.0) for t, tf in q_tokens.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores = []
        for i, tokens in enumerate(self.doc_tokens):
            dot = 0.0
            for t, qv in q_vec.items():
                if t in tokens:
                    dot += qv * tokens[t] * self.idf[t]
            sim = dot / (q_norm * self.doc_norms[i])
            if sim > 0:
                scores.append((self.docs[i], sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


class DenseRetriever:
    """
    Embedding-based backend. Imports sentence-transformers lazily so the module
    stays importable without it. Use this once you've proven it beats TF-IDF on
    your eval set.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self.docs: list[dict] = []
        self._emb = None
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy
            self._model = SentenceTransformer(self.model_name)

    def index(self, docs: list[dict]) -> None:
        self._ensure_model()
        self.docs = docs
        texts = [record_to_text(d) for d in docs]
        self._emb = self._model.encode(texts, normalize_embeddings=True,
                                       show_progress_bar=False)

    def search(self, query: str, k: int = 5) -> list[tuple[dict, float]]:
        self._ensure_model()
        import numpy as np
        q = self._model.encode([query], normalize_embeddings=True)[0]
        sims = self._emb @ q
        idx = sims.argsort()[::-1][:k]
        return [(self.docs[i], float(sims[i])) for i in idx]

class Reranker:
    """
    Cross-encoder reranker. Takes a query and a list of candidate documents,
    scores each (query, document) pair jointly, and returns them re-sorted.
    Slower than the retrievers, so run it only on a small candidate set.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, hits: list, top_k: int = 5) -> list:
        self._ensure_model()
        if not hits:
            return []
        docs = [doc for doc, _ in hits]
        pairs = [(query, record_to_text(doc)) for doc in docs]
        scores = self._model.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def build_context(hits: list[tuple[dict, float]]) -> str:
    lines = []
    for doc, score in hits:
        lines.append(
            f"[score={score:.3f}] {doc['product_id']} | {doc['category']} | "
            + ", ".join(f"{k}={v}" for k, v in doc["attributes"].items())
            + f" | price={doc['list_price_eur']} | stock={doc['stock_qty']}"
        )
    return "\n".join(lines)


def load_products(path: str) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _demo() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", default="data/synthetic/products.jsonl")
    ap.add_argument("--query", default="316SS ball valve electric high pressure")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    docs = load_products(args.products)
    r = TfidfRetriever()
    r.index(docs)
    hits = r.search(args.query, k=args.k)
    print(f"Query: {args.query}\n")
    print(build_context(hits))


if __name__ == "__main__":
    _demo()


