"""LoRA SFT warmup trainer teaching output formatting and vectorization idioms."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from vecopt.training.utils import build_default_lora_config, filter_supported_kwargs


def run_sft_training(
    sft_jsonl: Path,
    output_dir: Path,
    *,
    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    epochs: int = 2,
    max_steps: int = -1,
    learning_rate: float = 2e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
    max_seq_length: int = 1536,
    merge_output_dir: Path | None = None,
) -> Path:
    """Fine-tune a LoRA adapter on verified SFT chat pairs and optionally merge weights."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    records: list[dict[str, Any]] = []
    with sft_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No SFT records found in {sft_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered_rows = [
        {
            "text": tokenizer.apply_chat_template(
                rec["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }
        for rec in records
    ]
    dataset = Dataset.from_list(rendered_rows)

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=dtype,
        device_map="auto" if use_cuda else None,
        use_kernels=False,
    )

    lora_cfg = build_default_lora_config(r=16, lora_alpha=32)

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_kwargs = {
        "output_dir": str(output_dir),
        "learning_rate": learning_rate,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "logging_steps": 5,
        "save_strategy": "epoch" if max_steps < 0 else "no",
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "bf16": use_bf16,
        "fp16": use_cuda and not use_bf16,
        "gradient_checkpointing": True,
        "dataset_text_field": "text",
        "max_seq_length": max_seq_length,
        "max_length": max_seq_length,
        "report_to": "none",
    }
    sft_cfg = SFTConfig(**filter_supported_kwargs(SFTConfig, cfg_kwargs))

    trainer_kwargs = {
        "model": model,
        "args": sft_cfg,
        "train_dataset": dataset,
        "peft_config": lora_cfg,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
    }
    trainer = SFTTrainer(**filter_supported_kwargs(SFTTrainer, trainer_kwargs))
    trainer.train()

    adapter_dir = output_dir / "final_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    if merge_output_dir is not None:
        merge_output_dir.mkdir(parents=True, exist_ok=True)
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merge_output_dir))
        tokenizer.save_pretrained(str(merge_output_dir))
        return merge_output_dir

    return adapter_dir
