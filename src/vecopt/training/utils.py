"""Shared training configuration, LoRA defaults, and TRL compatibility helpers."""

from __future__ import annotations

import inspect
from typing import Any


def resolve_compute_dtype(device: str = "auto") -> tuple[str, Any, bool, bool]:
    """Resolve runtime device and safe precision; bfloat16 training requires Ampere+ (SM >= 8.0)."""
    import torch

    resolved_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else device
    if resolved_device == "auto":
        resolved_device = "cpu"

    if resolved_device != "cuda":
        return resolved_device, torch.float32, False, False

    major, _ = torch.cuda.get_device_capability(0)
    # PyTorch reports is_bf16_supported()=True on Turing (e.g. T4 SM 7.5), but TRL's
    # chunked_logprob addmm(..., out_dtype=float32) rejects BFloat16 below SM 8.0.
    use_bf16 = major >= 8 and torch.cuda.is_bf16_supported()
    if use_bf16:
        return "cuda", torch.bfloat16, True, False
    return "cuda", torch.float16, False, True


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
