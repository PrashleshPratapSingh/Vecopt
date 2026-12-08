"""GRPO RL post-training loop driven by deterministic sandbox execution rewards."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from vecopt.eval.prompts import SYSTEM_PROMPT, build_task_prompt, extract_python_code
from vecopt.rewards import compute_reward
from vecopt.sandbox import SandboxSession, evaluate_candidate
from vecopt.schemas import load_tasks_jsonl
from vecopt.training.ref_cache import CachedTaskEval, load_ref_cache, precompute_ref_cache
from vecopt.training.utils import build_default_lora_config, filter_supported_kwargs


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
    return str(completion)


def build_sandbox_reward_fn(
    ref_cache: dict[str, CachedTaskEval],
    session: SandboxSession,
    *,
    rollout_log_path: Path | None = None,
    candidate_timeout_s: float = 8.0,
) -> Any:
    """Create a TRL-compatible reward_func executing candidates in SandboxSession."""

    def vecopt_sandbox_reward(completions: list[Any], task_id: list[str], **_: Any) -> list[float]:
        rewards: list[float] = []
        log_rows: list[str] = []

        for comp, tid in zip(completions, task_id, strict=True):
            cached = ref_cache[tid]
            raw_text = _completion_to_text(comp)
            code = extract_python_code(raw_text)
            res = evaluate_candidate(
                cached.task,
                code,
                cached.bundle,
                cached.fast_cases,
                cached.scale_case,
                warmup_runs=1,
                timed_runs=3,
                timeout_s=candidate_timeout_s,
                session=session,
            )
            rew = compute_reward(res)
            rewards.append(float(rew.total_reward))

            if rollout_log_path is not None:
                log_rows.append(
                    json.dumps(
                        {
                            "task_id": tid,
                            "reward": rew.total_reward,
                            "reason": rew.reason,
                            "passed_cases": res.passed_cases,
                            "total_cases": res.total_cases,
                            "speedup": res.speedup,
                            "error_type": res.error_type,
                            "error_detail": res.error_detail,
                            "code": code,
                        }
                    )
                )

        if rollout_log_path is not None and log_rows:
            rollout_log_path.parent.mkdir(parents=True, exist_ok=True)
            with rollout_log_path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(log_rows) + "\n")

        return rewards

    return vecopt_sandbox_reward


def run_grpo_training(
    corpus_path: Path,
    output_dir: Path,
    *,
    model_path_or_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    ref_cache_file: Path | None = None,
    max_steps: int = 200,
    num_generations: int = 4,
    learning_rate: float = 1e-6,
    beta: float = 0.04,
    batch_size: int = 1,
    grad_accum: int = 4,
    max_prompt_length: int = 1024,
    max_completion_length: int = 768,
    save_steps: int = 50,
) -> Path:
    """Run LoRA GRPO training against cached ReferenceBundles and SandboxSession."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tasks = load_tasks_jsonl(corpus_path)
    if not tasks:
        raise ValueError(f"No tasks found in {corpus_path}")

    if ref_cache_file is None or not ref_cache_file.exists():
        cache_dir = output_dir / "ref_cache"
        ref_cache_file = precompute_ref_cache(corpus_path, cache_dir)
    ref_cache = load_ref_cache(ref_cache_file)

    rows = [
        {
            "task_id": task.task_id,
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_task_prompt(task)},
            ],
        }
        for task in tasks
        if task.task_id in ref_cache
    ]
    train_dataset = Dataset.from_list(rows)

    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_id,
        dtype=dtype,
        device_map="auto" if use_cuda else None,
        use_kernels=False,
    )

    lora_cfg = build_default_lora_config(r=16, lora_alpha=32)

    output_dir.mkdir(parents=True, exist_ok=True)
    grpo_kwargs = {
        "output_dir": str(output_dir),
        "learning_rate": learning_rate,
        "max_steps": max_steps,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "generation_batch_size": max(num_generations, batch_size * grad_accum),
        "num_generations": num_generations,
        "max_completion_length": max_completion_length,
        "beta": beta,
        "logging_steps": 1,
        "save_steps": save_steps,
        "bf16": use_bf16,
        "fp16": use_cuda and not use_bf16,
        "gradient_checkpointing": True,
        "report_to": "none",
    }
    grpo_cfg = GRPOConfig(**filter_supported_kwargs(GRPOConfig, grpo_kwargs))
    rollout_log = output_dir / "grpo_rollouts.jsonl"

    with SandboxSession() as session:
        reward_fn = build_sandbox_reward_fn(ref_cache, session, rollout_log_path=rollout_log)
        trainer_kwargs = {
            "model": model,
            "args": grpo_cfg,
            "train_dataset": train_dataset,
            "reward_funcs": [reward_fn],
            "peft_config": lora_cfg,
            "processing_class": tokenizer,
            "tokenizer": tokenizer,
        }
        trainer = GRPOTrainer(**filter_supported_kwargs(GRPOTrainer, trainer_kwargs))
        trainer.train()

    final_dir = output_dir / "final_grpo_adapter"
    trainer.model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return final_dir
