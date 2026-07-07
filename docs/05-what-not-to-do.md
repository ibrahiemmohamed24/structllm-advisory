# 05 — What NOT to Do

> *Where do early-stage teams waste money and time on LLM infrastructure, and what
> should they avoid?*

This is the most valuable document in the repo, because the cheapest mistakes to
fix are the ones you never make.

---

## The seven expensive mistakes

### 1. Fine-tuning before measuring a baseline

**The mistake:** "We have data, so we'll train a model on it." The team spends
weeks on a fine-tune that a retrieval system would have beaten for free.

**The fix:** Always measure the cheap baseline first (`rag.py` + zero-shot, CPU).
Fine-tune only the tasks that provably fail it. *This is the single highest-ROI
rule in the whole repo.*

### 2. Buying a GPU before usage is predictable

**The mistake:** A workstation GPU sits at 5% utilization while the team
pre-launch. They've converted flexible opex into sunk capex for compute they
aren't using.

**The fix:** Rent on-demand until utilization is steady and high. See
[03 — Infrastructure](03-infrastructure.md).

### 3. Measuring training loss instead of task accuracy

**The mistake:** A beautiful descending loss curve and a product that still gets
the answers wrong. Loss is not the metric your users feel.

**The fix:** Per-task metrics on a held-out set (`evaluate.py`). Loss is a
training diagnostic, not a quality measure.

### 4. Picking the model from a leaderboard

**The mistake:** Choosing a 70B flagship because it tops a benchmark, then
discovering you can't afford to serve it — and that a 4B cleared your actual bar.

**The fix:** Pick the **smallest** model that passes *your* eval set. See
[01 — Model Selection](01-model-selection.md).

### 5. Treating raw tables as training data

**The mistake:** Dumping a CSV into a fine-tuning script and expecting the model
to "learn the data." It learns nothing useful, because there's no task.

**The fix:** Convert rows into `(instruction, input, output)` triples with exact
labels (`build_instructions.py`). The data prep *is* the project.

### 6. Leaving training boxes running idle

**The mistake:** The bill that shocks teams is never the hourly rate — it's the
GPU that ran all weekend after the job finished.

**The fix:** Per-second billing, scale-to-zero serverless for inference, and a
hard habit of tearing down training pods the moment a run ends.

### 7. Hard-coding knowledge into weights that changes weekly

**The mistake:** Fine-tuning catalog facts (prices, stock) into the model, then
re-training every time the catalog changes.

**The fix:** Put volatile facts in **retrieval**, not weights. Re-index in
seconds; never re-train for a price change.

---

## Direct answers to the questions a good consultant gets asked

These are the questions on the brief, answered the way an honest engineer would.

### "What's the first question you'd ask a founder who says 'install an LLM on a server and train it on our data'?"

**"What does a correct answer look like, and how will we measure whether we got
it?"**

Because nine times out of ten the real need is *grounding* (retrieval over their
data), not *training* (changing the model's weights). The framing "install and
train" assumes the expensive path before anyone has shown it's necessary. The
measurement question forces a definition of success before a penny is spent, and
it usually reveals that retrieval — not fine-tuning — is what they actually want.

### "£200/month, structured/tabular data: fine-tune, RAG, or hybrid? No 'it depends.'"

**Start with RAG. Add a small fine-tuned adapter for the one or two tasks RAG
provably can't handle. So: a hybrid, but RAG-first and fine-tune-last — never the
reverse.**

The reasoning: structured data is keyword-dense and changes often. Retrieval
grounds answers in live records with zero training and instant updates, and a
pure-lexical baseline (shipped here, no GPU) is hard to beat. At £200/month you
cannot afford to re-train on every catalog change, and you don't need to. You
reach for a 4B QLoRA adapter only for tasks that are about *behavior* (consistent
formatting, a fixed output schema, a reasoning pattern) rather than *facts* — and
only after the eval set shows RAG falling short. That's a hybrid, but the order is
the whole point.

### "Most common mistake in self-hosting LLMs, and what it cost?"

The recurring one is **provisioning for training-shaped load and paying for it
24/7** — a large GPU bought or rented always-on, sitting near-idle because
inference traffic is light and bursty pre-launch. The cost is rarely a dramatic
single event; it's a steady monthly drain of compute that's switched on and
unused, often dwarfing what the team would have paid for the actual work on
per-second pricing. The fix is boring and effective: separate training (bursty,
rented by the second) from inference (small, scale-to-zero), and never leave a GPU
running idle.

### "A fine-tune that went wrong, and how you'd fix it."

The classic structured-data failure: a model fine-tuned to emit JSON that produces
*almost*-valid JSON — a trailing comma, an unquoted key, a hallucinated field —
often enough to break downstream parsing. The root causes are usually an
inconsistent prompt format (fixed by using the tokenizer's chat template, as
`finetune.py` does), an unbalanced task mix that let the model drift, and — most
importantly — **no JSON-validity metric in the eval**, so the problem was invisible
until production. The fix is to score `tabular_extract` on *JSON-valid AND
key-exact* (as `evaluate.py` does), constrain or validate generation at inference
time, and add failing cases back into the training set. The meta-lesson: the bug
wasn't really the model — it was the missing metric.

---

## The one-line summary

> **Measure the cheap thing first. Ground with retrieval. Fine-tune small, only
> what the numbers demand. Rent compute, and never leave it idle.**

← Back to [README](../README.md)
