"""
structllm.build_instructions


Turns raw structured records into an *instruction-tuning* dataset.

This is the single most under-appreciated step in any "fine-tune an LLM on our
data" project. Raw tables are not training data. A model learns the *task*, and
the task must be expressed as (instruction, input, output) triples where the
output is **grounded** in the structured input — never hallucinated.

We generate several task families, each targeting a real product feature:

  1. spec_qa          : answer a question about a product's attributes
  2. price_reason     : explain whether a price is high/low vs. market index
  3. supplier_pick    : choose the better supplier given a constraint
  4. recommend        : suggest products to a buyer from their history
  5. tabular_extract  : convert a free-text request into a structured filter

Every output is computed *programmatically from the data* so we have a perfect
ground-truth label. This lets us (a) train and (b) evaluate honestly — a luxury
you lose the moment you hand-write answers.

Run:
    python -m structllm.build_instructions --data data/synthetic --out data/processed
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _fmt_attrs(attrs: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in attrs.items())


def _record_to_block(p: dict) -> str:
    """Render a product row as the compact structured context the model sees."""
    return (
        f"product_id={p['product_id']} | category={p['category']} | "
        f"{_fmt_attrs(p['attributes'])} | list_price_eur={p['list_price_eur']} | "
        f"stock_qty={p['stock_qty']} | monthly_demand={p['monthly_demand']}"
    )



# Task generators. Each returns a list of {instruction, input, output, task}


def task_spec_qa(rng, products, n):
    out = []
    askable = ["list_price_eur", "stock_qty", "monthly_demand", "category"]
    for _ in range(n):
        p = rng.choice(products)
        field = rng.choice(askable + list(p["attributes"]))
        if field in p["attributes"]:
            val = p["attributes"][field]
        else:
            val = p[field]
        q = f"What is the {field.replace('_', ' ')} of {p['product_id']}?"
        out.append({
            "task": "spec_qa",
            "instruction": "Answer the question using ONLY the product record. "
                           "If the field is absent, say so.",
            "input": f"RECORD:\n{_record_to_block(p)}\n\nQUESTION: {q}",
            "output": f"The {field.replace('_', ' ')} of {p['product_id']} is {val}.",
        })
    return out


def task_price_reason(rng, products, market_by_cat, n):
    out = []
    for _ in range(n):
        p = rng.choice(products)
        idx_series = market_by_cat[p["category"]]
        latest = idx_series[-1]["price_index"]
        # Heuristic ground truth: compare price to a category-scaled fair band.
        cat_prices = [q["list_price_eur"] for q in products
                      if q["category"] == p["category"]]
        med = sorted(cat_prices)[len(cat_prices) // 2]
        ratio = p["list_price_eur"] / med
        if ratio > 1.25:
            verdict = "above"
        elif ratio < 0.8:
            verdict = "below"
        else:
            verdict = "in line with"
        out.append({
            "task": "price_reason",
            "instruction": "Compare the product's list price to the category "
                           "median and state whether it is above, below, or in "
                           "line with the market. Give the ratio.",
            "input": (f"RECORD:\n{_record_to_block(p)}\n"
                      f"CATEGORY_MEDIAN_PRICE_EUR={med:.2f}\n"
                      f"MARKET_INDEX_LATEST={latest}"),
            "output": (f"At {p['list_price_eur']} EUR it is {verdict} the category "
                       f"median of {med:.2f} EUR (ratio {ratio:.2f})."),
        })
    return out


def task_supplier_pick(rng, suppliers, n):
    out = []
    for _ in range(n):
        a, b = rng.sample(suppliers, 2)
        constraint = rng.choice(["fastest delivery", "most reliable",
                                 "lowest minimum order"])
        if constraint == "fastest delivery":
            winner = a if a["avg_lead_time_days"] <= b["avg_lead_time_days"] else b
            why = "lower average lead time"
        elif constraint == "most reliable":
            winner = a if a["reliability"] >= b["reliability"] else b
            why = "higher on-time reliability"
        else:
            winner = a if a["min_order_value_eur"] <= b["min_order_value_eur"] else b
            why = "lower minimum order value"
        out.append({
            "task": "supplier_pick",
            "instruction": f"Pick the better supplier for the goal: {constraint}. "
                           "Name the winner and the deciding field.",
            "input": (f"A: {json.dumps(a)}\nB: {json.dumps(b)}"),
            "output": f"{winner['supplier_id']} — {why}.",
        })
    return out


def task_recommend(rng, products, tx_by_buyer, n):
    by_id = {p["product_id"]: p for p in products}
    buyers = list(tx_by_buyer)
    out = []
    for _ in range(n):
        buyer = rng.choice(buyers)
        hist = tx_by_buyer[buyer]
        cats = {}
        for t in hist:
            cats[t["category"]] = cats.get(t["category"], 0) + t["qty"]
        if not cats:
            continue
        top_cat = max(cats, key=cats.get)
        # recommend in-stock, in-category products not yet bought
        bought = {t["product_id"] for t in hist}
        cands = [p for p in products
                 if p["category"] == top_cat and p["product_id"] not in bought
                 and p["stock_qty"] > 0]
        if not cands:
            continue
        cands.sort(key=lambda p: p["monthly_demand"], reverse=True)
        recs = [p["product_id"] for p in cands[:3]]
        out.append({
            "task": "recommend",
            "instruction": "Recommend up to 3 in-stock products in the buyer's "
                           "most-purchased category, ranked by demand. Return IDs.",
            "input": (f"BUYER={buyer}\nTOP_CATEGORY={top_cat}\n"
                      f"CANDIDATES:\n" +
                      "\n".join(_record_to_block(p) for p in cands[:8])),
            "output": ", ".join(recs),
        })
    return out


def task_tabular_extract(rng, n):
    """NL request -> structured JSON filter. Teaches schema-faithful extraction."""
    cats = list({"hydraulic_hose", "ball_valve", "bearing", "industrial_pump"})
    out = []
    for _ in range(n):
        cat = rng.choice(cats)
        max_price = rng.choice([50, 100, 250, 500, 1000])
        region = rng.choice(["DE", "IT", "CN", "US"])
        nl = (f"Find me {cat.replace('_', ' ')}s under {max_price} euros "
              f"from {region} suppliers that are in stock.")
        filt = {
            "category": cat,
            "max_price_eur": max_price,
            "supplier_region": region,
            "in_stock": True,
        }
        out.append({
            "task": "tabular_extract",
            "instruction": "Convert the request into a JSON filter with keys: "
                           "category, max_price_eur, supplier_region, in_stock. "
                           "Output JSON only.",
            "input": nl,
            "output": json.dumps(filt),
        })
    return out


def build(data_dir: str, out_dir: str, seed: int = 7,
          per_task: int = 1500) -> dict:
    rng = random.Random(seed)
    d = Path(data_dir)
    products = _read_jsonl(d / "products.jsonl")
    suppliers = _read_jsonl(d / "suppliers.jsonl")
    market = _read_jsonl(d / "market.jsonl")
    tx = _read_jsonl(d / "transactions.jsonl")

    market_by_cat: dict[str, list] = {}
    for row in market:
        market_by_cat.setdefault(row["category"], []).append(row)

    tx_by_buyer: dict[str, list] = {}
    for t in tx:
        tx_by_buyer.setdefault(t["buyer_id"], []).append(t)

    examples = []
    examples += task_spec_qa(rng, products, per_task)
    examples += task_price_reason(rng, products, market_by_cat, per_task)
    examples += task_supplier_pick(rng, suppliers, per_task)
    examples += task_recommend(rng, products, tx_by_buyer, per_task)
    examples += task_tabular_extract(rng, per_task)
    rng.shuffle(examples)

    # 80/10/10 split, stratified-ish by shuffling first
    n = len(examples)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    splits = {
        "train": examples[:n_train],
        "val": examples[n_train:n_train + n_val],
        "test": examples[n_train + n_val:],
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total": n,
        "splits": {k: len(v) for k, v in splits.items()},
        "tasks": sorted({e["task"] for e in examples}),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--per-task", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    summary = build(args.data, args.out, args.seed, args.per_task)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
