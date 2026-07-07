# 04 — Phased Roadmap

> *We're thinking: prototype on a smaller model first, then scale up. Does that
> make sense? What are the milestones and decision points?*

## TL;DR

Yes — prototype small first. But the right axis isn't "small model → big model."
It's **"cheapest method that works → more expensive method, only when an eval gate
says so."** Each phase ends at a **decision gate** with a measured number that
either unlocks the next phase or sends you back.

---

## The phases

### Phase 0 — Define the bar (days, ~£0)

Before any model, write down what "good enough to ship" means as a **number per
task**. For our example: spec_qa ≥ 0.95 exact-match, tabular_extract ≥ 0.90 JSON
key-exact, recommend ≥ 0.6 precision@3, etc.

Then build the eval set (`build_instructions.py` does this from your data).

**Gate 0:** You have a 100-300 example eval set and a target score per task.
*Without this, every later decision is a guess.*

---

### Phase 1 — Retrieval baseline (days, ~£0, no GPU)

Stand up the cheapest possible system: retrieval over your structured records
(`rag.py`, TF-IDF, CPU) feeding a small instruct model zero-shot.

Measure it on the eval set.

**Gate 1:** Which tasks already clear the bar with retrieval alone?
- Tasks that pass → **done. Do not fine-tune them.**
- Tasks that fail → carry forward to Phase 2.

This single gate saves most teams the entire cost of Phase 2 for most of their
tasks.

---

### Phase 2 — Small-model fine-tune (1-2 weeks, <£10 compute)

For the tasks that failed Gate 1, fine-tune **Qwen3-4B** with QLoRA
(`finetune.py`). Re-run the eval harness.

**Gate 2:** Does the 4B adapter clear the bar on the remaining tasks?
- Yes → ship it. You're done; you never needed a bigger model.
- No, but close → tune data quality / task mix / LoRA rank before scaling.
- No, and plateaued → carry forward to Phase 3.

> Most structured-data products end here. A 4B QLoRA + retrieval covers a
> surprising amount of real product surface.

---

### Phase 3 — Scale the model, not the ambition (as needed)

Only the tasks that genuinely plateaued at 4B move to **Qwen3-8B** (or a 14B if
8B still falls short). Same pipeline, same eval, bigger base.

**Gate 3:** Does the larger model clear the bar, and is the inference cost
justified by the value of those specific tasks? If the extra few points cost 2×
the serving bill for a low-value feature, the answer may be "ship the 4B and skip
the feature for now."

---

### Phase 4 — Hardening & serving (ongoing)

Once a model clears its gates: add monitoring (track the eval metrics on live
traffic samples), set up an inference endpoint sized to real latency needs, and
establish a re-eval cadence so quality doesn't silently drift as your catalog
changes.

---

## The roadmap as a decision tree

```
Phase 0: define the bar + build eval set
   │
Phase 1: retrieval baseline (CPU, ~£0)
   ├─ passes the bar ───────────────► SHIP (no training)
   └─ fails ──┐
              ▼
Phase 2: Qwen3-4B QLoRA (<£10)
   ├─ passes ───────────────────────► SHIP
   ├─ close → improve data, retry
   └─ plateaus ──┐
                 ▼
Phase 3: Qwen3-8B / 14B (as needed)
   ├─ passes & cost justified ──────► SHIP
   └─ not justified ────────────────► ship smaller, defer feature
                 │
                 ▼
Phase 4: harden, serve, monitor, re-eval
```

---

## Why this beats "small model then scale up"

The naive plan scales the *model*. This plan scales *spend along the cheapest
axis that moves the metric* — and at every step the default outcome is "you can
stop here." Teams that scale the model by reflex end up serving a 14B when a 4B
plus retrieval would have shipped weeks earlier for a tenth of the cost.

The decision gates are the product. The models are interchangeable behind them.

→ Next: [05 — What NOT to do](05-what-not-to-do.md)
