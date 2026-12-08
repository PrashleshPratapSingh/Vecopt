"""Zero-shot local baseline evaluator running open coder models against the sandbox."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from vecopt.eval.prompts import (
    SYSTEM_PROMPT,
    build_task_prompt,
    extract_python_code,
    geometric_mean_speedup,
)
from vecopt.fuzz import generate_fast_cases, generate_scale_case
from vecopt.rewards import compute_reward
from vecopt.sandbox import SandboxSession, compute_reference_bundle, evaluate_candidate
from vecopt.schemas import RewardBreakdown, SandboxResult, TaskSpec, load_tasks_jsonl


@dataclass(slots=True)
class BaselineEntry:
    """Single task evaluation record."""

    task: TaskSpec
    prompt: str
    raw_completion: str
    extracted_code: str
    gen_seconds: float
    sandbox_result: SandboxResult
    reward: RewardBreakdown


def _load_model_and_tokenizer(
    model_id: str,
    device: str,
    *,
    adapter_path: Path | None = None,
) -> tuple[Any, Any, str]:
    """Load HF causal LM (with optional PEFT LoRA adapter) for 6GB VRAM or CPU fallback."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ML dependencies not installed. Run `uv sync --extra ml` first."
        ) from exc

    resolved_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else device
    if resolved_device == "auto":
        resolved_device = "cpu"

    if resolved_device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    typer.echo(f"Loading model `{model_id}` on device={resolved_device} dtype={dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=resolved_device if resolved_device == "cuda" else None,
        use_kernels=False,
    )
    if adapter_path is not None:
        from peft import PeftModel

        typer.echo(f"Attaching PEFT adapter `{adapter_path}`...")
        model = PeftModel.from_pretrained(model, str(adapter_path)).merge_and_unload()
    if resolved_device != "cuda":
        model = model.to(resolved_device)
    model.eval()
    return model, tokenizer, resolved_device


def _generate_completion(
    model: Any,
    tokenizer: Any,
    device: str,
    task: TaskSpec,
    *,
    max_new_tokens: int,
) -> tuple[str, str, float]:
    """Generate a single deterministic rewrite for task."""
    import torch

    user_prompt = build_task_prompt(task)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_s = time.perf_counter() - t0
    new_tokens = output_ids[0, prompt_len:]
    raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return user_prompt, raw_text, gen_s


def _write_reports(
    entries: list[BaselineEntry],
    *,
    model_id: str,
    device: str,
    report_path: Path,
    rollouts_path: Path,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rollouts_path.parent.mkdir(parents=True, exist_ok=True)

    with rollouts_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            record = {
                "task_id": entry.task.task_id,
                "category": entry.task.category,
                "gen_seconds": round(entry.gen_seconds, 3),
                "extracted_code": entry.extracted_code,
                "raw_completion": entry.raw_completion,
                "sandbox": entry.sandbox_result.to_dict(),
                "reward": entry.reward.total_reward,
                "reward_reason": entry.reward.reason,
            }
            handle.write(json.dumps(record) + "\n")

    results = [e.sandbox_result for e in entries]
    total = len(entries)
    syntax_ok = sum(1 for r in results if r.syntax_valid)
    ast_ok = sum(1 for r in results if r.ast_valid)
    passed = sum(1 for r in results if r.all_passed)
    faster_2x = sum(
        1 for r in results if r.all_passed and r.speedup is not None and r.speedup >= 2.0
    )
    safe_gmean = geometric_mean_speedup(results, safe_fallback=True)
    solved_gmean = geometric_mean_speedup(results, safe_fallback=False)
    avg_reward = sum(e.reward.total_reward for e in entries) / max(total, 1)

    lines = [
        f"# Baseline Evaluation Report — `{model_id}`",
        "",
        f"- **Device:** `{device}`",
        f"- **Tasks Evaluated:** `{total}`",
        f"- **Syntax Valid:** `{syntax_ok}/{total}` ({100.0 * syntax_ok / max(total, 1):.1f}%)",
        f"- **AST Valid:** `{ast_ok}/{total}` ({100.0 * ast_ok / max(total, 1):.1f}%)",
        f"- **Equivalence Pass@1:** `{passed}/{total}` ({100.0 * passed / max(total, 1):.1f}%)",
        f"- **Verified >= 2.0x Speedup:** `{faster_2x}/{total}`",
        f"- **Safe Geometric-Mean Speedup (all tasks, fallback=1.0x):** `{safe_gmean:.2f}x`",
        f"- **Solved-Only Geometric-Mean Speedup:** `{solved_gmean:.2f}x`",
        f"- **Mean Reward:** `{avg_reward:.3f}`",
        "",
        "## Per-Task Breakdown",
        "",
        "| Task ID | Category | Status | Passed Cases | Base (ms) | Cand (ms) | Speedup | Reward | Failure Reason |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for e in entries:
        r = e.sandbox_result
        status = "PASS" if r.all_passed else "FAIL"
        base_s = f"{r.baseline_ms:.2f}" if r.baseline_ms is not None else "-"
        cand_s = f"{r.candidate_ms:.2f}" if r.candidate_ms is not None else "-"
        spd_s = f"{r.speedup:.2f}x" if r.speedup is not None else "-"
        detail = "-" if r.all_passed else f"{r.error_type}: {(r.error_detail or '')[:70]}"
        detail = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{e.task.task_id}` | `{e.task.category}` | **{status}** | "
            f"{r.passed_cases}/{r.total_cases} | {base_s} | {cand_s} | {spd_s} | "
            f"{e.reward.total_reward:.2f} | {detail} |"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_baseline_eval(
    corpus_path: Path,
    *,
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    adapter_path: Path | None = None,
    device: str = "auto",
    max_new_tokens: int = 768,
    report_path: Path = Path("benchmarks/v01_baselines.md"),
    rollouts_path: Path = Path("benchmarks/v01_baseline_rollouts.jsonl"),
) -> list[BaselineEntry]:
    """Run zero-shot or adapter-tuned model evaluation over corpus_path and save reports."""
    tasks = load_tasks_jsonl(corpus_path)
    if not tasks:
        raise ValueError(f"No tasks found in {corpus_path}")

    model, tokenizer, resolved_device = _load_model_and_tokenizer(
        model_id, device, adapter_path=adapter_path
    )
    entries: list[BaselineEntry] = []

    with SandboxSession() as session:
        for idx, task in enumerate(tasks, start=1):
            names, fast_cases = generate_fast_cases(task.input_schema)
            scale_case = generate_scale_case(task.input_schema, task.scale_rows)
            bundle = compute_reference_bundle(
                task,
                fast_cases,
                scale_case,
                case_names=names,
                session=session,
            )

            user_prompt, raw_text, gen_s = _generate_completion(
                model,
                tokenizer,
                resolved_device,
                task,
                max_new_tokens=max_new_tokens,
            )
            extracted = extract_python_code(raw_text)
            res = evaluate_candidate(
                task,
                extracted,
                bundle,
                fast_cases,
                scale_case,
                session=session,
            )
            rew = compute_reward(res)

            entries.append(
                BaselineEntry(
                    task=task,
                    prompt=user_prompt,
                    raw_completion=raw_text,
                    extracted_code=extracted,
                    gen_seconds=gen_s,
                    sandbox_result=res,
                    reward=rew,
                )
            )
            status = "PASS" if res.all_passed else f"FAIL ({res.error_type})"
            spd = f"{res.speedup:.2f}x" if res.speedup is not None else "n/a"
            typer.echo(
                f"[{idx:02d}/{len(tasks):02d}] {status:<24} {task.task_id:<26} | "
                f"cases={res.passed_cases:2d}/{res.total_cases:2d} | "
                f"speedup={spd:>7} | reward={rew.total_reward:5.2f} | gen={gen_s:.1f}s"
            )
            if not res.all_passed and res.error_detail:
                typer.echo(f"          -> {res.error_detail}")

    _write_reports(
        entries,
        model_id=model_id,
        device=resolved_device,
        report_path=report_path,
        rollouts_path=rollouts_path,
    )
    return entries
