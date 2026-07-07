"""
structllm.adapters

Adapters that map a real-world product CSV into the internal record shape the
pipeline expects. The rest of the system never changes; only this file knows the
source schema. Add a new adapter per data source.

Internal record shape (see data_gen.py):
    {
        "product_id", "category", "brand", "attributes": {...},
        "list_price_eur", "stock_qty", "monthly_demand", "rating", "reviews"
    }

Sephora adapter maps the Kaggle "product_info.csv" schema:
    product_id, product_name, brand_name, rating, reviews, price_usd,
    primary_category, secondary_category, loves_count, size, ...
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _clean(text: str) -> str:
    """Repair the common mojibake in this dataset (UTF-8 read as Latin-1)."""
    if not text:
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _to_float(value: str):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def sephora_row_to_record(row: dict) -> dict | None:
    """Map one Sephora CSV row to an internal record, or None if unusable."""
    price = _to_float(row.get("price_usd"))
    rating = _to_float(row.get("rating"))
    name = _clean(row.get("product_name", "").strip())
    brand = _clean(row.get("brand_name", "").strip())

    # Skip rows missing the fields the pipeline needs.
    if not name or not brand or price is None:
        return None

    category = (row.get("primary_category") or "").strip() or "Uncategorized"
    secondary = (row.get("secondary_category") or "").strip()
    reviews = int(_to_float(row.get("reviews")) or 0)
    loves = int(_to_float(row.get("loves_count")) or 0)
    size = _clean((row.get("size") or "").strip())

    attributes = {
        "product_name": name,
        "brand": brand,
        "category": category,
    }
    if secondary:
        attributes["subcategory"] = secondary
    if size:
        attributes["size"] = size
    if rating is not None:
        attributes["rating"] = round(rating, 2)
    attributes["reviews"] = reviews

    return {
        "product_id": row.get("product_id", "").strip(),
        "category": category,
        "brand": brand,
        "attributes": attributes,
        # Keep the USD figure but expose it under the field the pipeline reads.
        "list_price_eur": round(price, 2),
        "stock_qty": loves,          # popularity proxy; real stock unknown
        "monthly_demand": reviews,   # review count as a demand proxy
        "rating": round(rating, 2) if rating is not None else None,
        "reviews": reviews,
    }


def convert_sephora(csv_path: str, out_path: str,
                    brands: list[str] | None = None,
                    limit: int | None = None) -> dict:
    """
    Convert product_info.csv to products.jsonl in the internal shape.

    brands : if given, keep only these brands (case-insensitive).
    limit  : cap the number of output records.
    """
    src = Path(csv_path)
    wanted = {b.lower() for b in brands} if brands else None

    records = []
    with src.open(encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rec = sephora_row_to_record(row)
            if rec is None:
                continue
            if wanted and rec["brand"].lower() not in wanted:
                continue
            records.append(rec)
            if limit and len(records) >= limit:
                break

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Small summary
    by_brand: dict[str, int] = {}
    for r in records:
        by_brand[r["brand"]] = by_brand.get(r["brand"], 0) + 1

    return {
        "input": str(src),
        "output": str(out),
        "records": len(records),
        "brands": dict(sorted(by_brand.items(), key=lambda x: -x[1])),
    }


def list_brands(csv_path: str, top: int = 40) -> list[tuple[str, int]]:
    """Count products per brand, to help choose which brands to compare."""
    counts: dict[str, int] = {}
    with Path(csv_path).open(encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            brand = _clean((row.get("brand_name") or "").strip())
            price = _to_float(row.get("price_usd"))
            if brand and price is not None:
                counts[brand] = counts.get(brand, 0) + 1
    return sorted(counts.items(), key=lambda x: -x[1])[:top]


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert real product CSV to internal jsonl")
    ap.add_argument("csv", help="path to product_info.csv")
    ap.add_argument("--out", default="data/real/products.jsonl")
    ap.add_argument("--brands", nargs="*", default=None,
                    help="keep only these brands (space separated)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--list-brands", action="store_true",
                    help="just list the top brands and exit")
    args = ap.parse_args()

    if args.list_brands:
        for brand, n in list_brands(args.csv):
            print(f"{n:5d}  {brand}")
        return

    summary = convert_sephora(args.csv, args.out, args.brands, args.limit)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
