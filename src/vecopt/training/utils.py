"""Shared training configuration, LoRA defaults, and TRL compatibility helpers."""

from __future__ import annotations

import inspect
from typing import Any


def filter_supported_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments to match the installed TRL/Transformers signature."""
    sig = inspect.signature(cls.__init__)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def build_default_lora_config(*, r: int = 16, lora_alpha: int = 32) -> Any:
    """Create a standard Qwen2.5-Coder LoRA configuration."""
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
