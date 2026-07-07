# 03 — Infrastructure

> *Self-hosted server vs. cloud GPU (RunPod, Lambda, AWS). What are the trade-offs
> for an early-stage team with a modest compute budget?*

## TL;DR

**Rent, don't buy — until your usage is steady and predictable.** For an
early-stage team, on-demand cloud GPUs (RunPod / Lambda) for training and a small
always-on instance (or a serverless endpoint) for inference is almost always the
right call. Buying a GPU server makes sense only after you can show sustained,
predictable utilization.

---

## The core distinction: training vs. inference compute

These are different workloads with different cost shapes, and conflating them is a
classic early mistake.

| | Training / fine-tuning | Inference / serving |
|---|------------------------|---------------------|
| Pattern | bursty — runs for hours, then idle | steady — must be available when users are |
| VRAM driver | optimizer states, batch size, seq length | model weights + KV cache |
| Best procurement | **on-demand / spot**, pay only while running | small **always-on** or **serverless/scale-to-zero** |
| Mistake to avoid | leaving a training box running idle | paying for a big GPU 24/7 at low utilization |

A budget team should **rent bursty training by the second** and **serve inference
on the smallest thing that meets latency** — often scale-to-zero serverless so
idle endpoints cost nothing.

---

## VRAM sizing cheat-sheet

Rule of thumb for a dense model:

- **Inference, 4-bit:** ≈ model-size-in-billions × 0.6 GB, plus KV cache.
  Qwen3-4B ≈ ~3 GB; Qwen3-8B ≈ ~6 GB.
- **QLoRA training, 4-bit base:** roughly 2-3× the inference figure once you add
  activations and optimizer states for the adapters. An 8B QLoRA fits on 16-24 GB.
- **Full fine-tuning:** ~4× model size for optimizer states alone — 60 GB+ for a
  7B. This is why budget teams don't do it.

For 70B-class models in FP16 you need ~140 GB of VRAM — multi-GPU or heavy
quantization. For this product, you almost certainly never go there.

---

## Cloud GPU pricing (mid-2026, representative on-demand)

Prices move constantly and vary by region, tier, and spot vs. on-demand — always
check the live console. Representative recent figures:

| GPU | VRAM | RunPod (on-demand) | Lambda | Hyperscaler (AWS/GCP/Azure) |
|-----|------|--------------------|--------|------------------------------|
| RTX 4090 | 24 GB | from ~$0.34-0.69/hr | — | not typically offered |
| A100 80GB | 80 GB | from ~$1.49/hr | from ~$1.99/hr (40GB) | ~$3-4/hr+ |
| H100 | 80 GB | from ~$2.39-2.89/hr | from ~$2.49-3.29/hr | ~$6-12/hr |

Key takeaways for a small team:

- **Neo-clouds (RunPod, Lambda, Vast.ai, Spheron) are 2-5× cheaper than
  hyperscalers** for raw GPU. For experimentation and fine-tuning, start there.
- **Spot / community pricing** cuts another 40-60% if your job tolerates
  interruption — fine-tuning checkpoints make training interruption-tolerant.
- **A 24 GB RTX 4090 is the budget hero** for this product: it trains a Qwen3-4B
  or 8B QLoRA and serves either model comfortably, at well under $1/hr.
- **Watch the hidden costs:** storage per GB/month, egress (some neo-clouds charge
  none — a real advantage), and idle time. The bill that surprises teams is almost
  always idle time, not the hourly rate.

---

## Self-hosted: when (and only when) it makes sense

Buying hardware trades a high fixed cost for a low marginal cost. It pays off only
when utilization is high and steady. A useful sanity check: a single workstation
GPU costs roughly the equivalent of **months of continuous cloud rental**. If you
won't keep it busy, you're pre-paying for compute you won't use.

Buy when **all** of these are true:

- [ ] Inference traffic is steady and predictable (not spiky pre-launch demand)
- [ ] You'd keep a GPU >50-60% utilized around the clock
- [ ] Data-residency or privacy rules genuinely require on-prem
- [ ] You have someone who can own driver/CUDA/ops maintenance

Until then, renting keeps your capital free and lets you change GPU class as your
needs change — which, pre-launch, they will.

---

## Recommended starting stack for a £200/month budget

1. **Fine-tuning:** RunPod or Lambda, on-demand RTX 4090 / A100, spun up only for
   training runs. Budget impact: pennies to a few pounds per experiment.
2. **Inference:** start with a **serverless / scale-to-zero** endpoint so you pay
   per request, not per hour. Graduate to a small always-on instance only when
   sustained traffic makes that cheaper.
3. **Retrieval:** runs on CPU. The TF-IDF backend in this repo needs no GPU at
   all; a dense-embedding upgrade is a small, cheap CPU/GPU job.
4. **Storage:** keep adapters (tiny) and the synthetic/eval data in object
   storage; they're megabytes, not gigabytes.

At this budget, the dominant line item should be **inference**, not training —
and if it isn't, you're probably training too often without an eval-driven reason.

→ Next: [04 — Phased Roadmap](04-phased-roadmap.md)
