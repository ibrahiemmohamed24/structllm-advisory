# 01 — Model Selection

> *Which open-weight families are best suited for domain-specific structured-data
> reasoning, and how do you evaluate them?*

## TL;DR

Default to the **Qwen3 dense family** for structured-data reasoning, sized to your
hardware (start at **4B**, grow to **8B** only if your eval set demands it). Keep
**Mistral** and **Llama** as comparison baselines. Do not pick a model from a
leaderboard — pick it from a 200-example eval set built from *your* data.

---

## The current open-weight landscape (mid-2026)

Three families dominate the open-weight space for this kind of work. All ship
permissive-enough licenses for commercial use; verify the exact terms for your
case.

### Qwen3 (Alibaba) — the recommended default

The Qwen3 dense lineup spans **0.6B, 1.7B, 4B, 8B, 14B, 32B**, plus two
Mixture-of-Experts models (**30B-A3B** and the flagship **235B-A22B**), all under
Apache 2.0. Two properties make it the strongest default for structured reasoning:

- **Density-per-parameter is excellent.** Qwen's own technical report puts
  Qwen3-4B/8B base in the same ballpark as the older Qwen2.5-7B/14B — you get
  more capability per GB of VRAM, which is the whole game on a budget.
- **Hybrid thinking mode.** Every model can switch between a step-by-step
  reasoning mode and a fast direct mode. For numeric/constraint tasks (our
  `price_reason`, `supplier_pick`) thinking mode helps; for high-throughput
  extraction (`tabular_extract`) you turn it off for speed.

Practical sizing:

| Model | ~VRAM (4-bit, inference) | Good for |
|-------|--------------------------|----------|
| Qwen3-4B | ~3 GB | the right *starting* default; prototyping, edge, high throughput |
| Qwen3-8B | ~6 GB | the production workhorse; matches older 14B quality on 16-24 GB cards |
| Qwen3-14B / 32B | 10 GB+ | only when the eval set proves the smaller models plateau |
| Qwen3-30B-A3B (MoE) | ~20 GB to load | 8B-tier quality at ~3B inference speed; nice on unified-memory Macs |

### Mistral — strong, lean baselines

Mistral's small and mid-size instruct models are well-engineered, fast, and a good
A/B comparison point. They tend to be excellent at instruction-following and
extraction. Treat them as the "is Qwen3 actually winning on *my* task?" control.

### Llama (Meta) — the ecosystem incumbent

Llama models have the deepest tooling and community support. The license is
permissive but more restrictive than Apache 2.0 (notably the large-user clause and
attribution requirements). Keep one Llama model in your comparison set; reach for
it when you need a specific fine-tune, quantization, or serving integration that
the community has already built around Llama.

> **Don't over-index on the flagship.** A 235B MoE or a 70B dense model will top a
> benchmark, but for reading a product row and producing a grounded sentence, a
> 4-8B model that you can actually afford to serve will win on total value.

---

## How to evaluate — the part most teams skip

Leaderboards measure *general* ability on *public* benchmarks. Your product lives
or dies on a *narrow* ability over *your* data. These correlate weakly. The fix is
cheap:

### Step 1 — Build a 100-300 example eval set from your own data

This repo does exactly this. `build_instructions.py` turns structured rows into
graded `(instruction, input, output)` triples where the answer is computed from
the data, so the ground truth is exact. You do not need labelers for structured
tasks — the data *is* the label.

### Step 2 — Score with task-appropriate metrics, not loss

`evaluate.py` scores each task with the metric that reflects user value:

- `spec_qa` → field-level exact match
- `price_reason` → verdict accuracy (above / below / in line)
- `supplier_pick` → winner-id accuracy
- `recommend` → precision@k against the ranked ground truth
- `tabular_extract` → JSON-valid **and** key-exact

### Step 3 — Always measure the cheap baseline first

The shipped deterministic baseline scores **1.0** because the data is internally
consistent. More importantly, the TF-IDF retriever in `rag.py` gives you a
*zero-GPU, zero-training* baseline for the retrieval-shaped tasks. **You only
"earn" the cost of a bigger model or a fine-tune once you beat this baseline on
your own eval set.**

### Step 4 — Compare models on equal footing

Run the same eval harness against:

1. The cheap baseline (retrieval / rules)
2. Qwen3-4B zero-shot
3. Qwen3-8B zero-shot
4. A Mistral or Llama control
5. Your fine-tuned adapter (later)

Pick the smallest model whose score clears your product bar. That is the whole
decision, made on evidence instead of vibes.

---

## Decision checklist

- [ ] Eval set of 100-300 examples built from real data
- [ ] Cheap baseline (rules / retrieval) measured first
- [ ] Qwen3-4B and 8B scored zero-shot on the eval set
- [ ] At least one non-Qwen control (Mistral or Llama) included
- [ ] License terms checked for the specific model you'll ship
- [ ] Chosen the **smallest** model that clears the product bar

→ Next: [02 — Fine-tuning Pipeline](02-finetuning-pipeline.md)
