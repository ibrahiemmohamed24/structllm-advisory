# 06 - Case Study: When a Reranker Hurts

A record of adding a cross-encoder reranker to the retrieval pipeline, measuring
it, and finding that it degrades precision on this domain. Kept as documentation
because the negative result is more instructive than a working feature.

## Setup

Two-stage retrieval, mirroring a standard production RAG layout:

```
query -> DenseRetriever (top 20) -> Reranker (top 5)
```

- Retriever: `BAAI/bge-small-en-v1.5` bi-encoder (embeddings, cosine similarity)
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, a general-purpose
  cross-encoder trained on MS MARCO web passages

## What happened

Spot-checking looked fine until a stainless steel query returned carbon steel:

```
QUERY: stainless steel valve I can control electrically
BEFORE rerank: all top-5 results body_material=316SS      (correct)
AFTER  rerank: all top-5 results body_material=carbon_steel (wrong)
```

## Measuring it properly

The first evaluation metric (category match) showed no change at all - 1.00
before and after - because the retriever already returns the correct category
and the failures happen one level deeper, at the attribute level. The metric
was blind to the actual problem.

Lesson one: a metric that cannot see the failure will report success.

The corrected metric checks the attribute the query actually asks for
(precision@5 on the required attribute value):

```
[DOWN] before=1.00  after=0.00  (need body_material=316SS)
[DOWN] before=0.80  after=0.00  (need material=316SS)
[=   ] before=1.00  after=1.00  (need body_material=brass)
[=   ] before=1.00  after=1.00  (need material=PTFE)
[=   ] before=1.00  after=1.00  (need drive=diesel)
[=   ] before=1.00  after=1.00  (need precision_class=P4)

AVERAGE precision@5 before rerank: 0.967
AVERAGE precision@5 after  rerank: 0.667
VERDICT: reranker HURT
```

Reproduce with `python examples/eval_rerank.py`.

## Why it fails

The failures are isolated to one attribute: 316SS. The reranker was trained on
general web text, where "stainless steel" is lexically close to the literal
token "steel". The domain code "316SS" carries no meaning in general language,
so the model scores `carbon_steel` (contains "steel") above `316SS` for a
stainless steel query. Domain-neutral attributes (brass, PTFE, diesel, P4) are
unaffected because their query terms match the record vocabulary directly.

Lesson two: a general-purpose reranker inherits general-language priors. On
specialized vocabulary those priors can invert the correct ranking.

## Decision

- The `Reranker` class stays in `rag.py` as an optional component.
- It is NOT part of the default retrieval path.
- The dense retriever alone scores 0.967 on this eval; the reranker adds
  latency and removes 30 points of precision.

## If reranking is needed later

1. Fine-tune a cross-encoder on domain pairs (query, correct record) generated
   the same way `build_instructions.py` generates task data.
2. Or map domain codes to natural language at index time ("316SS" ->
   "316 stainless steel") so general models can match them.
3. Re-run `examples/eval_rerank.py` and only adopt the reranker if the number
   beats the retriever-only baseline.

The rule stays the same as everywhere else in this project: no component earns
its place in the pipeline without beating the cheaper baseline on a measured
eval.
