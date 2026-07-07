"""
structllm.evaluate


An honest, per-task evaluation harness. The golden rule of this whole project:
*you cannot manage what you cannot measure, and generic loss curves do not tell
you whether the product works.* Each task family gets the metric that actually
reflects user value:

  spec_qa         -> field-level exact match (did it read the right cell?)
  price_reason    -> verdict accuracy (above / below / in line)
  supplier_pick   -> winner-id accuracy
  recommend       -> ranked overlap (precision@k against ground truth)
  tabular_extract -> JSON-valid AND key-exact match

The harness is `model`-agnostic: you pass any callable `predict(instruction,
input) -> str`. We ship a **deterministic baseline solver** that "cheats" by
parsing the structured input directly. It gives an upper bound a fine-tuned
model should approach, and lets the whole pipeline be tested end-to-end with no
GPU. Swap in a real model call and the same harness scores it.

Run the baseline:
    python -m structllm.evaluate --data data/processed --split test
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable


PredictFn = Callable[[str, str], str]


def load_split(data_dir: str, split: str) -> list[dict]:
    path = Path(data_dir) / f"{split}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]



# A deterministic "oracle-ish" baseline. It reconstructs answers from the input
# text. This is intentionally rule-based: it demonstrates the eval works and
# sets the ceiling. A real LLM call would replace this.

def baseline_predict(instruction: str, inp: str) -> str:
    # tabular_extract
    if "JSON filter" in instruction:
        cat = None
        for c in ["hydraulic hose", "ball valve", "bearing", "industrial pump"]:
            if c in inp.lower():
                cat = c.replace(" ", "_")
        m_price = re.search(r"under (\d+) euros", inp)
        m_region = re.search(r"from ([A-Z]{2}) suppliers", inp)
        return json.dumps({
            "category": cat,
            "max_price_eur": int(m_price.group(1)) if m_price else None,
            "supplier_region": m_region.group(1) if m_region else None,
            "in_stock": True,
        })

    # supplier_pick
    if "better supplier" in instruction:
        a = json.loads(re.search(r"A: (\{.*\})", inp).group(1))
        b = json.loads(re.search(r"B: (\{.*\})", inp).group(1))
        if "fastest delivery" in instruction:
            w = a if a["avg_lead_time_days"] <= b["avg_lead_time_days"] else b
            return f"{w['supplier_id']} — lower average lead time."
        if "most reliable" in instruction:
            w = a if a["reliability"] >= b["reliability"] else b
            return f"{w['supplier_id']} — higher on-time reliability."
        w = a if a["min_order_value_eur"] <= b["min_order_value_eur"] else b
        return f"{w['supplier_id']} — lower minimum order value."

    # price_reason
    if "category median" in instruction:
        price = float(re.search(r"list_price_eur=([\d.]+)", inp).group(1))
        med = float(re.search(r"CATEGORY_MEDIAN_PRICE_EUR=([\d.]+)", inp).group(1))
        ratio = price / med
        verdict = ("above" if ratio > 1.25 else
                   "below" if ratio < 0.8 else "in line with")
        return (f"At {price} EUR it is {verdict} the category median of "
                f"{med:.2f} EUR (ratio {ratio:.2f}).")

    # recommend
    if "Recommend up to 3" in instruction:
        # candidates listed as product_id=... with monthly_demand
        cands = re.findall(r"product_id=(PRD-\d+).*?monthly_demand=(\d+)", inp)
        cands.sort(key=lambda x: int(x[1]), reverse=True)
        return ", ".join(c[0] for c in cands[:3])

    # spec_qa
    if "Answer the question" in instruction:
        m = re.search(r"What is the (.+?) of (PRD-\d+)\?", inp)
        field = m.group(1).replace(" ", "_")
        pid = m.group(2)
        rec = re.search(r"RECORD:\n(.+)", inp)
        block = rec.group(1)
        kv = dict(re.findall(r"(\w+)=([^|,]+)", block))
        val = kv.get(field, "").strip()
        return f"The {field.replace('_', ' ')} of {pid} is {val}."

    return ""



# Metrics

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def score_example(task: str, pred: str, gold: str) -> float:
    if task == "tabular_extract":
        try:
            p, g = json.loads(pred), json.loads(gold)
        except json.JSONDecodeError:
            return 0.0
        return 1.0 if p == g else 0.0

    if task == "recommend":
        p = [x.strip() for x in pred.split(",") if x.strip()]
        g = [x.strip() for x in gold.split(",") if x.strip()]
        if not g:
            return 0.0
        overlap = len(set(p[:len(g)]) & set(g))
        return overlap / len(g)

    if task in ("supplier_pick", "price_reason"):
        # key-token match: the decisive id / verdict
        return 1.0 if _norm(pred) == _norm(gold) else (
            0.5 if pred and gold and pred.split()[0] == gold.split()[0] else 0.0)

    if task == "spec_qa":
        return 1.0 if _norm(pred) == _norm(gold) else 0.0

    return 1.0 if _norm(pred) == _norm(gold) else 0.0


def evaluate(rows: list[dict], predict: PredictFn) -> dict:
    by_task_scores: dict[str, list[float]] = defaultdict(list)
    for ex in rows:
        pred = predict(ex["instruction"], ex.get("input", ""))
        s = score_example(ex["task"], pred, ex["output"])
        by_task_scores[ex["task"]].append(s)

    per_task = {t: round(sum(v) / len(v), 4) for t, v in by_task_scores.items()}
    overall = round(sum(sum(v) for v in by_task_scores.values())
                    / sum(len(v) for v in by_task_scores.values()), 4)
    return {
        "overall": overall,
        "per_task": per_task,
        "n": sum(len(v) for v in by_task_scores.values()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    rows = load_split(args.data, args.split)
    report = evaluate(rows, baseline_predict)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
