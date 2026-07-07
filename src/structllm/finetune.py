"""
structllm.finetune


Production-grade parameter-efficient fine-tuning (LoRA / QLoRA) for open-weight
instruction models on the structured-reasoning dataset built by
`build_instructions`.

Design decisions (and why they matter for a budget-constrained team):

* **QLoRA over full fine-tuning.** Full FT of a 7B model needs ~4x model size in
  VRAM for optimizer states (~60GB+). QLoRA loads the base in 4-bit and trains
  only low-rank adapters — a 7B fits comfortably in 16-24GB. This is the single
  biggest cost lever for a small team.

* **Adapters, not merged weights, by default.** Adapters are ~50-200MB. You can
  ship many task-specific adapters on top of one base, swap them at runtime, and
  roll back instantly. Merge only when you need maximum inference throughput.

* **Chat template from the tokenizer.** We never hand-roll prompt formatting;
  using the model's own chat template avoids a whole class of silent quality
  regressions.

This module imports heavy deps lazily so the repo stays importable (and testable)
on a machine with no GPU / no torch. Run it where the deps exist:

    pip install -r requirements-train.txt
    python -m structllm.finetune --config configs/qwen3_4b_qlora.yaml
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any



# Config — kept as a plain dataclass so it is testable without YAML deps.

@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen3-4B-Instruct"
    data_dir: str = "data/processed"
    output_dir: str = "outputs/qwen3-4b-structllm"

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    # Quantization
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"

    # Optimisation
    max_seq_len: int = 1024
    epochs: float = 3.0
    lr: float = 2e-4
    batch_size: int = 8
    grad_accum: int = 4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 20
    save_steps: int = 200
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        import yaml  # lazy
        raw = yaml.safe_load(Path(path).read_text())
        return cls(**raw)



# Prompt formatting — uses the tokenizer's chat template when available.

def format_example(tokenizer, ex: dict) -> str:
    user = ex["instruction"]
    if ex.get("input"):
        user += "\n\n" + ex["input"]
    messages = [
        {"role": "system", "content":
            "You are a precise assistant for a B2B structured-data platform. "
            "Answer strictly from the provided records."},
        {"role": "user", "content": user},
        {"role": "assistant", "content": ex["output"]},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False)
    # Fallback generic template
    return (f"<|system|>\n{messages[0]['content']}\n"
            f"<|user|>\n{user}\n<|assistant|>\n{ex['output']}")


def load_split(data_dir: str, name: str) -> list[dict]:
    path = Path(data_dir) / f"{name}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]



# The actual training entry point. Heavy imports live inside the function.
def train(cfg: TrainConfig) -> dict:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = None
    if cfg.load_in_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=quant,
        device_map="auto",
        torch_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
    )
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable params: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.3f}%)")

    train_rows = load_split(cfg.data_dir, "train")
    val_rows = load_split(cfg.data_dir, "val")
    train_ds = Dataset.from_dict(
        {"text": [format_example(tokenizer, e) for e in train_rows]})
    val_ds = Dataset.from_dict(
        {"text": [format_example(tokenizer, e) for e in val_rows]})

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        seed=cfg.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        dataset_text_field="text", max_seq_length=cfg.max_seq_len,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    return {"output_dir": cfg.output_dir,
            "trainable_pct": 100 * trainable / total}


def dry_run(cfg: TrainConfig) -> dict:
    """Validate config + data shape without importing torch. Useful in CI."""
    train_rows = load_split(cfg.data_dir, "train")
    val_rows = load_split(cfg.data_dir, "val")
    assert train_rows and val_rows, "empty splits"
    for r in train_rows[:50]:
        assert {"instruction", "output"} <= set(r), "missing keys"
    est_steps = int(len(train_rows) / (cfg.batch_size * cfg.grad_accum)
                    * cfg.epochs)
    return {
        "base_model": cfg.base_model,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "effective_batch": cfg.batch_size * cfg.grad_accum,
        "estimated_optimizer_steps": est_steps,
        "lora_r": cfg.lora_r,
        "status": "config_and_data_ok",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config path")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate config + data without GPU/torch")
    args = ap.parse_args()

    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    if args.dry_run:
        print(json.dumps(dry_run(cfg), indent=2))
    else:
        print(json.dumps(train(cfg), indent=2))


if __name__ == "__main__":
    main()
