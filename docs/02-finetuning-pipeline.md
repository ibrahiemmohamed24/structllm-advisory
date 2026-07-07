# 02 — Fine-tuning Pipeline

> *What's the realistic path from raw domain data to a fine-tuned model? What
> tooling, data preparation, and compute does it actually involve?*

## TL;DR

Raw tables are **not** training data. 80% of the work — and 80% of the quality —
is in turning structured rows into clean `(instruction, input, output)` triples.
The training itself is a small, cheap, well-trodden QLoRA run. This repo
implements the whole path end to end.

---

## The pipeline, stage by stage

```
raw structured data
      │  data_gen.py  (here: synthetic; in production: your DB export)
      ▼
instruction dataset            build_instructions.py
   (instruction, input, output) with exact ground-truth labels
      │
      ▼
train / val / test split       80 / 10 / 10, shuffled
      │
      ▼
QLoRA fine-tune                finetune.py  (HF + PEFT + TRL)
   4-bit base + low-rank adapters
      │
      ▼
evaluation                     evaluate.py  (per-task metrics)
      │
      ▼
ship the adapter (~50-200 MB), not the merged weights
```

### Stage 1 — Data preparation (the real work)

The single most under-appreciated truth in applied LLMs: **a model learns a task,
and the task must be written down as examples.** A table of products is not a task.
"Given this product record, answer this question, and here is the correct answer"
*is* a task.

For **structured** data you get a gift most teams don't: you can generate the
labels programmatically. `build_instructions.py` produces five task families and
computes every answer directly from the data — no human labeling, perfect ground
truth, and the same generator doubles as your eval-set builder.

Things that matter at this stage and quietly wreck quality if ignored:

- **Use the tokenizer's own chat template.** `finetune.py` calls
  `apply_chat_template`. Hand-rolling the prompt format is a top source of silent
  regressions.
- **Balance the task mix.** If one task dominates, the model forgets the others.
- **Hold out a real test split** the model never sees in training.
- **Keep raw records short and consistent.** A stable serialization (`key=value |
  key=value`) is easier to learn than free-form JSON soup.

### Stage 2 — Choose the fine-tuning method

| Method | VRAM for a 7-8B model | When to use |
|--------|----------------------|-------------|
| Full fine-tune | 60 GB+ (model + optimizer states) | almost never for a small team |
| LoRA (16-bit base) | ~18-24 GB | when you have a 24 GB+ card to spare |
| **QLoRA (4-bit base)** | **~10-16 GB** | **the default for budget teams** |

This repo defaults to **QLoRA**: the base model loads in 4-bit (NF4), and only
small low-rank adapter matrices are trained. A 4B model trains comfortably on a
single consumer card; an 8B fits on a 16-24 GB GPU.

Key config (`configs/qwen3_4b_qlora.yaml`):

```yaml
base_model: "Qwen/Qwen3-4B-Instruct"
lora_r: 16            # rank — capacity of the adapter
lora_alpha: 32        # scaling
load_in_4bit: true    # QLoRA
bnb_4bit_quant_type: "nf4"
epochs: 3.0
lr: 0.0002
batch_size: 8
grad_accum: 4         # effective batch = 32
max_seq_len: 1024
```

`finetune.py` prints the trainable-parameter fraction on start — for LoRA this is
typically well under 1% of the model, which is exactly why it's so cheap.

### Stage 3 — Train

```bash
pip install -e ".[train]"
structllm train --config configs/qwen3_4b_qlora.yaml
```

On the synthetic dataset (6,000 train examples, effective batch 32, 3 epochs)
this is roughly **560 optimizer steps** — minutes to a couple of hours on a single
mid-range GPU, costing well under a dollar of cloud compute. You can verify the
config and data shape with no GPU at all:

```bash
structllm train --config configs/qwen3_4b_qlora.yaml --dry-run
```

### Stage 4 — Evaluate, then decide

Run the same `evaluate.py` harness you used to pick the base model. Compare the
fine-tuned adapter against the zero-shot base and the cheap baseline. If the
adapter doesn't beat the baseline on *your* metrics, you've learned something
valuable for almost no money: you didn't need to fine-tune.

### Stage 5 — Ship the adapter, not the weights

Adapters are 50-200 MB. You can host many task-specific adapters on one base model
and swap them at request time. Merge into full weights only when you need maximum
inference throughput and have profiled that the adapter overhead matters.

---

## Realistic compute & cost

| Step | Compute | Wall-clock | Rough cost (cloud) |
|------|---------|-----------|--------------------|
| Data prep | CPU | minutes | ~£0 |
| QLoRA 4B, 3 epochs | 1× 16-24 GB GPU | tens of minutes | a few pennies to ~£1 |
| QLoRA 8B, 3 epochs | 1× 24 GB GPU | ~1-2 hours | ~£1-3 |
| Evaluation | CPU or same GPU | minutes | negligible |

The expensive part of "fine-tuning" is never the GPU. It's the iteration:
building the eval set, cleaning the data, and resisting the urge to train before
you've measured the baseline.

→ Next: [03 — Infrastructure](03-infrastructure.md)
