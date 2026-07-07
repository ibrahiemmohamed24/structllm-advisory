"""
structllm.cli


One entry point for the whole pipeline. Run `structllm <command> --help`.

    structllm gen           # generate synthetic structured data
    structllm build         # build instruction-tuning dataset
    structllm rag           # query the retriever
    structllm eval          # score a model (baseline by default)
    structllm train         # fine-tune (needs GPU + train extras)
    structllm pipeline      # gen -> build -> eval, end to end
"""
from __future__ import annotations

import argparse
import json
import sys

from structllm import data_gen, build_instructions, rag, evaluate


def cmd_gen(args):
    m = data_gen.build(args.out, args.n_products, args.n_tx, args.seed)
    print(json.dumps(m, indent=2))


def cmd_build(args):
    s = build_instructions.build(args.data, args.out, args.seed, args.per_task)
    print(json.dumps(s, indent=2))


def cmd_rag(args):
    docs = rag.load_products(args.products)
    r = rag.TfidfRetriever()
    r.index(docs)
    hits = r.search(args.query, k=args.k)
    print(f"Query: {args.query}\n")
    print(rag.build_context(hits))


def cmd_eval(args):
    rows = evaluate.load_split(args.data, args.split)
    report = evaluate.evaluate(rows, evaluate.baseline_predict)
    print(json.dumps(report, indent=2))


def cmd_train(args):
    from structllm.finetune import TrainConfig, train, dry_run
    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    fn = dry_run if args.dry_run else train
    print(json.dumps(fn(cfg), indent=2))


def cmd_pipeline(args):
    print(">> generating synthetic data")
    data_gen.build(args.synth, args.n_products, args.n_tx, args.seed)
    print(">> building instructions")
    build_instructions.build(args.synth, args.proc, args.seed, args.per_task)
    print(">> evaluating baseline")
    rows = evaluate.load_split(args.proc, "test")
    report = evaluate.evaluate(rows, evaluate.baseline_predict)
    print(json.dumps(report, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="structllm")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="generate synthetic structured data")
    g.add_argument("--out", default="data/synthetic")
    g.add_argument("--n-products", type=int, default=2000)
    g.add_argument("--n-tx", type=int, default=12000)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=cmd_gen)

    b = sub.add_parser("build", help="build instruction dataset")
    b.add_argument("--data", default="data/synthetic")
    b.add_argument("--out", default="data/processed")
    b.add_argument("--per-task", type=int, default=1500)
    b.add_argument("--seed", type=int, default=7)
    b.set_defaults(func=cmd_build)

    r = sub.add_parser("rag", help="query the retriever")
    r.add_argument("--products", default="data/synthetic/products.jsonl")
    r.add_argument("--query", required=True)
    r.add_argument("-k", type=int, default=5)
    r.set_defaults(func=cmd_rag)

    e = sub.add_parser("eval", help="evaluate (baseline solver)")
    e.add_argument("--data", default="data/processed")
    e.add_argument("--split", default="test")
    e.set_defaults(func=cmd_eval)

    t = sub.add_parser("train", help="fine-tune (GPU)")
    t.add_argument("--config", default=None)
    t.add_argument("--dry-run", action="store_true")
    t.set_defaults(func=cmd_train)

    pl = sub.add_parser("pipeline", help="gen -> build -> eval")
    pl.add_argument("--synth", default="data/synthetic")
    pl.add_argument("--proc", default="data/processed")
    pl.add_argument("--n-products", type=int, default=2000)
    pl.add_argument("--n-tx", type=int, default=12000)
    pl.add_argument("--per-task", type=int, default=1500)
    pl.add_argument("--seed", type=int, default=42)
    pl.set_defaults(func=cmd_pipeline)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
