"""
structllm-advisory


A reference architecture and working toolkit for applying open-weight LLMs to
structured / tabular B2B data: synthetic data generation, instruction-dataset
construction, retrieval (RAG), QLoRA fine-tuning, and honest per-task evaluation.
"""
__version__ = "0.1.0"

__all__ = [
    "data_gen",
    "build_instructions",
    "rag",
    "evaluate",
    "finetune",
    "cli",
]
