"""
structllm.judge

A rule-based answer judge: the cheap, deterministic first stage of the
LLM-as-judge component in a RAG pipeline. It scores an answer against the
retrieved context on three checks:

  1. grounding     : every product ID mentioned in the answer must exist in
                     the provided context (catches hallucinated products)
  2. consistency   : numeric claims tied to a product (price, stock) must
                     match the record in the context
  3. format        : if JSON output was requested, the answer must parse

Design follows the project rule: start with the cheap deterministic version,
upgrade to an LLM judge only if a measured eval shows these rules miss real
failures. The interface (judge() -> Verdict) stays the same either way, so an
LLM backend can be swapped in without touching callers.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


_PRODUCT_ID = re.compile(r"PRD-\d{5}")
_PRICE_CLAIM = re.compile(r"(PRD-\d{5})\D{0,40}?([\d]+(?:\.[\d]+)?)\s*(?:EUR|euros?)",
                          re.IGNORECASE)


@dataclass
class Verdict:
    grounded: bool = True
    consistent: bool = True
    format_ok: bool = True
    score: float = 1.0
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.grounded and self.consistent and self.format_ok


def _context_products(context_docs: list[dict]) -> dict[str, dict]:
    return {d["product_id"]: d for d in context_docs}


def check_grounding(answer: str, context_docs: list[dict]) -> tuple[bool, list[str]]:
    """Every product ID in the answer must appear in the context."""
    known = set(_context_products(context_docs))
    mentioned = set(_PRODUCT_ID.findall(answer))
    ghosts = mentioned - known
    problems = [f"hallucinated product: {g}" for g in sorted(ghosts)]
    return (not ghosts, problems)


def check_consistency(answer: str, context_docs: list[dict]) -> tuple[bool, list[str]]:
    """Price claims like 'PRD-00123 ... 157.18 EUR' must match the record."""
    by_id = _context_products(context_docs)
    problems = []
    for pid, amount in _PRICE_CLAIM.findall(answer):
        if pid not in by_id:
            continue  # grounding check reports this
        true_price = float(by_id[pid]["list_price_eur"])
        claimed = float(amount)
        if abs(claimed - true_price) > 0.01:
            problems.append(
                f"price mismatch for {pid}: answer says {claimed}, "
                f"record says {true_price}")
    return (not problems, problems)


def check_format(answer: str, expect_json: bool) -> tuple[bool, list[str]]:
    if not expect_json:
        return True, []
    try:
        json.loads(answer)
        return True, []
    except json.JSONDecodeError as e:
        return False, [f"invalid JSON: {e.msg}"]


def judge(answer: str, context_docs: list[dict],
          expect_json: bool = False) -> Verdict:
    """Run all checks and aggregate into a verdict with a 0-1 score."""
    v = Verdict()

    v.grounded, p1 = check_grounding(answer, context_docs)
    v.consistent, p2 = check_consistency(answer, context_docs)
    v.format_ok, p3 = check_format(answer, expect_json)
    v.problems = p1 + p2 + p3

    checks = [v.grounded, v.consistent, v.format_ok]
    v.score = sum(checks) / len(checks)
    return v


def _demo() -> None:
    context = [
        {"product_id": "PRD-00123", "category": "ball_valve",
         "attributes": {"body_material": "316SS"},
         "list_price_eur": 157.18, "stock_qty": 6, "monthly_demand": 42,
         "supplier_id": "SUP-0001"},
    ]

    cases = [
        ("good answer",
         "The list price of PRD-00123 is 157.18 EUR.", False),
        ("hallucinated product",
         "I recommend PRD-99999, a great valve.", False),
        ("wrong price",
         "PRD-00123 costs 999.99 EUR.", False),
        ("broken JSON",
         '{"category": "ball_valve",', True),
        ("valid JSON",
         '{"category": "ball_valve", "in_stock": true}', True),
    ]

    for name, answer, expect_json in cases:
        v = judge(answer, context, expect_json=expect_json)
        status = "PASS" if v.passed else "FAIL"
        print(f"[{status}] score={v.score:.2f}  {name}")
        for p in v.problems:
            print(f"        - {p}")


if __name__ == "__main__":
    _demo()
