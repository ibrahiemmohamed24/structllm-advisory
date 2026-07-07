"""
structllm.data_gen


Generates a realistic, fully-synthetic B2B structured dataset for a niche
industrial-supply marketplace. The dataset is designed to exercise *structured
data reasoning* — the kind of task where an LLM must read tabular rows, reason
over numeric/categorical fields, and produce grounded natural-language output.

Nothing here touches a real customer. Everything is generated from seeded RNG so
the corpus is deterministic and reproducible (critical for honest evaluation).

Entities

- suppliers   : who sells the product (region, reliability, lead time)
- products    : the catalog (category, specs, price history, stock)
- market      : per-category market reference prices over time
- transactions: historical buy events (used for recommendation signals)

Run:
    python -m structllm.data_gen --out data/synthetic --n-products 2000
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from pathlib import Path


# Domain vocabulary — a fictional "industrial fastener & fluid-power" niche.
# Chosen because it has rich structured attributes (material, thread, pressure
# rating) that force genuine reasoning rather than keyword matching.


CATEGORIES = {
    "hydraulic_hose": {
        "attrs": {
            "inner_diameter_mm": [6, 8, 10, 12, 16, 19, 25],
            "max_pressure_bar": [210, 280, 350, 420, 700],
            "reinforcement": ["1-wire", "2-wire", "4-spiral", "6-spiral"],
            "material": ["NBR", "EPDM", "PTFE"],
        },
        "base_price": 18.0,
        "price_drivers": {"max_pressure_bar": 0.04, "inner_diameter_mm": 0.9},
    },
    "ball_valve": {
        "attrs": {
            "port_size_inch": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
            "max_pressure_bar": [16, 40, 63, 100, 160],
            "body_material": ["brass", "316SS", "carbon_steel", "PVC"],
            "actuation": ["manual", "pneumatic", "electric"],
        },
        "base_price": 24.0,
        "price_drivers": {"port_size_inch": 22.0, "max_pressure_bar": 0.35},
    },
    "bearing": {
        "attrs": {
            "bore_mm": [10, 15, 20, 25, 30, 40, 50],
            "type": ["deep_groove", "angular_contact", "tapered_roller", "thrust"],
            "sealing": ["open", "2RS", "ZZ"],
            "precision_class": ["P0", "P6", "P5", "P4"],
        },
        "base_price": 9.5,
        "price_drivers": {"bore_mm": 0.8},
    },
    "industrial_pump": {
        "attrs": {
            "flow_lpm": [20, 50, 100, 250, 500, 1000],
            "head_m": [10, 20, 40, 80, 160],
            "drive": ["electric", "diesel", "hydraulic"],
            "material": ["cast_iron", "316SS", "bronze"],
        },
        "base_price": 320.0,
        "price_drivers": {"flow_lpm": 1.1, "head_m": 2.4},
    },
}

REGIONS = ["DE", "IT", "PL", "TR", "CN", "IN", "US"]
REGION_LEADTIME = {"DE": 5, "IT": 7, "PL": 6, "TR": 12, "CN": 35, "IN": 30, "US": 14}
REGION_RELIABILITY = {"DE": 0.96, "IT": 0.92, "PL": 0.90, "TR": 0.84,
                      "CN": 0.80, "IN": 0.78, "US": 0.93}

START_DATE = date(2023, 1, 1)
MONTHS = 30  # 2.5 years of monthly market history


@dataclass
class Supplier:
    supplier_id: str
    name: str
    region: str
    reliability: float          # 0-1, on-time delivery rate
    avg_lead_time_days: int
    min_order_value_eur: float


@dataclass
class Product:
    product_id: str
    category: str
    supplier_id: str
    attributes: dict
    list_price_eur: float
    stock_qty: int
    monthly_demand: int
    introduced: str             # ISO date


def _seeded(seed: int) -> random.Random:
    return random.Random(seed)


def gen_suppliers(rng: random.Random, n: int = 40) -> list[Supplier]:
    suppliers = []
    for i in range(n):
        region = rng.choice(REGIONS)
        base_rel = REGION_RELIABILITY[region]
        rel = round(min(0.99, max(0.55, rng.gauss(base_rel, 0.05))), 3)
        lead = max(2, int(rng.gauss(REGION_LEADTIME[region], 4)))
        suppliers.append(
            Supplier(
                supplier_id=f"SUP-{i:04d}",
                name=f"{region}-Components-{i:03d}",
                region=region,
                reliability=rel,
                avg_lead_time_days=lead,
                min_order_value_eur=float(rng.choice([0, 100, 250, 500, 1000])),
            )
        )
    return suppliers


def _price_for(cat_name: str, attrs: dict, rng: random.Random) -> float:
    spec = CATEGORIES[cat_name]
    price = spec["base_price"]
    for field, mult in spec["price_drivers"].items():
        price += attrs.get(field, 0) * mult
    # material / class premiums
    premium_terms = {"316SS": 1.6, "PTFE": 1.5, "bronze": 1.4, "P4": 1.8,
                     "electric": 1.3, "6-spiral": 1.7, "diesel": 1.5}
    for v in attrs.values():
        if isinstance(v, str) and v in premium_terms:
            price *= premium_terms[v]
    price *= rng.uniform(0.9, 1.15)  # supplier-level noise
    return round(price, 2)


def gen_products(rng: random.Random, suppliers: list[Supplier],
                 n: int = 2000) -> list[Product]:
    products = []
    for i in range(n):
        cat_name = rng.choice(list(CATEGORIES))
        spec = CATEGORIES[cat_name]
        attrs = {field: rng.choice(values)
                 for field, values in spec["attrs"].items()}
        sup = rng.choice(suppliers)
        price = _price_for(cat_name, attrs, rng)
        # demand inversely related to price, with category noise
        demand = max(1, int(rng.gauss(120 - math.log1p(price) * 12, 25)))
        intro = START_DATE + timedelta(days=rng.randint(0, MONTHS * 30))
        products.append(
            Product(
                product_id=f"PRD-{i:05d}",
                category=cat_name,
                supplier_id=sup.supplier_id,
                attributes=attrs,
                list_price_eur=price,
                stock_qty=max(0, int(rng.gauss(demand * 1.5, demand))),
                monthly_demand=demand,
                introduced=intro.isoformat(),
            )
        )
    return products


def gen_market_series(rng: random.Random) -> list[dict]:
    """Monthly market reference price index per category (base=100)."""
    rows = []
    for cat in CATEGORIES:
        level = 100.0
        # each category gets its own drift + volatility regime
        drift = rng.uniform(-0.4, 0.9)
        vol = rng.uniform(1.5, 4.5)
        for m in range(MONTHS):
            level += drift + rng.gauss(0, vol)
            level = max(60.0, level)
            d = START_DATE + timedelta(days=30 * m)
            rows.append({
                "category": cat,
                "month": d.isoformat(),
                "price_index": round(level, 2),
            })
    return rows


def gen_transactions(rng: random.Random, products: list[Product],
                     n: int = 12000) -> list[dict]:
    """Historical purchase events — the substrate for recommendation signals."""
    buyers = [f"BUY-{i:04d}" for i in range(150)]
    # give each buyer a category affinity so recommendations are learnable
    affinity = {b: rng.sample(list(CATEGORIES), k=rng.randint(1, 2))
                for b in buyers}
    rows = []
    for _ in range(n):
        buyer = rng.choice(buyers)
        liked = affinity[buyer]
        if rng.random() < 0.75:
            pool = [p for p in products if p.category in liked]
        else:
            pool = products
        p = rng.choice(pool)
        qty = rng.randint(1, 20)
        d = START_DATE + timedelta(days=rng.randint(0, MONTHS * 30))
        rows.append({
            "buyer_id": buyer,
            "product_id": p.product_id,
            "category": p.category,
            "qty": qty,
            "unit_price_eur": p.list_price_eur,
            "total_eur": round(qty * p.list_price_eur, 2),
            "date": d.isoformat(),
        })
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build(out_dir: str, n_products: int = 2000, n_tx: int = 12000,
          seed: int = 42) -> dict:
    rng = _seeded(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    suppliers = gen_suppliers(rng)
    products = gen_products(rng, suppliers, n_products)
    market = gen_market_series(rng)
    tx = gen_transactions(rng, products, n_tx)

    _write_jsonl(out / "suppliers.jsonl", [asdict(s) for s in suppliers])
    _write_jsonl(out / "products.jsonl", [asdict(p) for p in products])
    _write_jsonl(out / "market.jsonl", market)
    _write_jsonl(out / "transactions.jsonl", tx)

    manifest = {
        "seed": seed,
        "counts": {
            "suppliers": len(suppliers),
            "products": len(products),
            "market_rows": len(market),
            "transactions": len(tx),
        },
        "categories": list(CATEGORIES),
        "regions": REGIONS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic B2B structured data")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n-products", type=int, default=2000)
    ap.add_argument("--n-tx", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    manifest = build(args.out, args.n_products, args.n_tx, args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
