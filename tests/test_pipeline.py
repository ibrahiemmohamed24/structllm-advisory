"""End-to-end tests for the structllm pipeline (CPU-only, no GPU deps)."""
import json
import tempfile
from pathlib import Path

import pytest

from structllm import data_gen, build_instructions, rag, evaluate
from structllm.finetune import TrainConfig, dry_run


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    manifest = data_gen.build(str(out), n_products=200, n_tx=800, seed=1)
    return out, manifest


def test_data_gen_counts(synthetic):
    out, manifest = synthetic
    assert manifest["counts"]["products"] == 200
    assert (out / "products.jsonl").exists()
    assert (out / "market.jsonl").exists()


def test_data_gen_deterministic(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    data_gen.build(str(a), n_products=50, n_tx=100, seed=99)
    data_gen.build(str(b), n_products=50, n_tx=100, seed=99)
    assert (a / "products.jsonl").read_text() == (b / "products.jsonl").read_text()


def test_build_instructions(synthetic, tmp_path):
    out, _ = synthetic
    proc = tmp_path / "proc"
    summary = build_instructions.build(str(out), str(proc), per_task=100)
    assert summary["total"] == 500
    assert set(summary["tasks"]) == {
        "spec_qa", "price_reason", "supplier_pick",
        "recommend", "tabular_extract"}
    for split in ("train", "val", "test"):
        rows = [json.loads(l) for l in
                (proc / f"{split}.jsonl").read_text().splitlines()]
        assert all({"instruction", "output", "task"} <= set(r) for r in rows)


def test_rag_retrieval_relevance(synthetic):
    out, _ = synthetic
    docs = rag.load_products(str(out / "products.jsonl"))
    r = rag.TfidfRetriever()
    r.index(docs)
    hits = r.search("ball valve 316SS electric", k=5)
    assert hits, "retriever returned nothing"
    # top hit should be a ball_valve given the strong lexical signal
    assert hits[0][0]["category"] == "ball_valve"
    # scores must be sorted descending
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_evaluation_baseline_perfect(synthetic, tmp_path):
    out, _ = synthetic
    proc = tmp_path / "proc"
    build_instructions.build(str(out), str(proc), per_task=100)
    rows = evaluate.load_split(str(proc), "test")
    report = evaluate.evaluate(rows, evaluate.baseline_predict)
    # The deterministic baseline should solve its own ground truth.
    assert report["overall"] >= 0.99
    for task, score in report["per_task"].items():
        assert score >= 0.95, f"{task} regressed to {score}"


def test_finetune_dry_run(synthetic, tmp_path):
    out, _ = synthetic
    proc = tmp_path / "proc"
    build_instructions.build(str(out), str(proc), per_task=100)
    cfg = TrainConfig(data_dir=str(proc), base_model="Qwen/Qwen3-4B")
    info = dry_run(cfg)
    assert info["status"] == "config_and_data_ok"
    assert info["n_train"] > 0
    assert info["effective_batch"] == cfg.batch_size * cfg.grad_accum


def test_score_example_partial_recommend():
    # 2 of 3 correct -> 2/3
    s = evaluate.score_example("recommend", "A, B, X", "A, B, C")
    assert abs(s - 2 / 3) < 1e-6


def test_score_example_invalid_json():
    s = evaluate.score_example("tabular_extract", "not json", '{"a":1}')
    assert s == 0.0
