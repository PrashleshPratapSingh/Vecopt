"""Command-line interface for vecopt sandbox verification and benchmarking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from vecopt.corpus import build_merged_dataset, generate_procedural_tasks
from vecopt.eval.baseline import run_baseline_eval
from vecopt.fuzz import generate_fast_cases, generate_scale_case
from vecopt.miner.pipeline import run_mining_pipeline
from vecopt.miner.sources import iter_hf_jupyter_sources, iter_local_sources
from vecopt.rewards import compute_reward
from vecopt.sandbox import compute_reference_bundle, evaluate_candidate
from vecopt.schemas import load_tasks_jsonl
from vecopt.training import build_sft_dataset, precompute_ref_cache

app = typer.Typer(help="vecopt: Verifiable RL Python/Pandas optimization sandbox & CLI.")


@app.command("check-corpus")
def check_corpus(
    corpus_path: Annotated[
        Path,
        typer.Option("--corpus", help="Path to TaskSpec JSONL file."),
    ] = Path("corpus/seed_dev/tasks.jsonl"),
    verify_fast_refs: Annotated[
        bool,
        typer.Option(
            "--verify-fast/--no-verify-fast",
            help="Also validate reference_fast_code implementations when present.",
        ),
    ] = True,
) -> None:
    """Validate all tasks in a JSONL corpus through the fuzzer and isolated sandbox."""
    tasks = load_tasks_jsonl(corpus_path)
    if not tasks:
        typer.echo("No tasks found.")
        raise typer.Exit(code=1)

    failures = 0
    for task in tasks:
        names, fast_cases = generate_fast_cases(task.input_schema)
        scale_case = generate_scale_case(task.input_schema, task.scale_rows)
        bundle = compute_reference_bundle(
            task,
            fast_cases,
            scale_case,
            case_names=names,
        )

        if verify_fast_refs and task.reference_fast_code:
            res = evaluate_candidate(
                task,
                task.reference_fast_code,
                bundle,
                fast_cases,
                scale_case,
            )
            rew = compute_reward(res)
            status = "PASS" if res.all_passed else f"FAIL ({res.error_type}: {res.error_detail})"
            speed_str = f"{res.speedup:.2f}x" if res.speedup is not None else "n/a"
            typer.echo(
                f"[{status}] {task.task_id:<26} | base={bundle.baseline_ms:7.2f}ms | "
                f"fast={res.candidate_ms or 0.0:6.2f}ms | speedup={speed_str:>7} | "
                f"reward={rew.total_reward:.2f}"
            )
            if not res.all_passed:
                failures += 1
        else:
            typer.echo(
                f"[BASE] {task.task_id:<26} | base={bundle.baseline_ms:7.2f}ms | "
                f"peak={bundle.baseline_peak_mb:5.2f}MB"
            )

    if failures:
        raise typer.Exit(code=1)


@app.command("verify-candidate")
def verify_candidate(
    task_id: Annotated[str, typer.Argument(help="Task ID inside corpus JSONL.")],
    candidate_file: Annotated[Path, typer.Argument(help="Path to candidate Python file.")],
    corpus_path: Annotated[
        Path,
        typer.Option("--corpus", help="Path to TaskSpec JSONL file."),
    ] = Path("corpus/seed_dev/tasks.jsonl"),
) -> None:
    """Verify and benchmark a candidate Python file against a specific TaskSpec."""
    tasks = {t.task_id: t for t in load_tasks_jsonl(corpus_path)}
    if task_id not in tasks:
        typer.echo(f"Task '{task_id}' not found in {corpus_path}")
        raise typer.Exit(code=1)

    task = tasks[task_id]
    candidate_code = candidate_file.read_text(encoding="utf-8")
    names, fast_cases = generate_fast_cases(task.input_schema)
    scale_case = generate_scale_case(task.input_schema, task.scale_rows)
    bundle = compute_reference_bundle(task, fast_cases, scale_case, case_names=names)
    res = evaluate_candidate(task, candidate_code, bundle, fast_cases, scale_case)
    rew = compute_reward(res)

    typer.echo(
        f"task={task.task_id} passed={res.passed_cases}/{res.total_cases} "
        f"all_passed={res.all_passed} speedup={res.speedup} reward={rew.total_reward:.3f}"
    )
    if res.error_detail:
        typer.echo(f"error={res.error_type}: {res.error_detail}")
    if not res.all_passed:
        raise typer.Exit(code=1)


@app.command("eval-baseline")
def eval_baseline(
    corpus_path: Annotated[
        Path,
        typer.Option("--corpus", help="Path to TaskSpec JSONL file."),
    ] = Path("corpus/seed_dev/tasks.jsonl"),
    model_id: Annotated[
        str,
        typer.Option("--model", help="Hugging Face model ID."),
    ] = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    adapter_path: Annotated[
        Path | None,
        typer.Option("--adapter", help="Optional PEFT LoRA adapter directory."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Device: auto, cuda, or cpu."),
    ] = "auto",
    max_new_tokens: Annotated[
        int,
        typer.Option("--max-new-tokens", help="Maximum generated tokens per task."),
    ] = 768,
    report_path: Annotated[
        Path,
        typer.Option("--report", help="Output Markdown benchmark path."),
    ] = Path("benchmarks/v01_baselines.md"),
    rollouts_path: Annotated[
        Path,
        typer.Option("--rollouts", help="Output JSONL path for full completions & failures."),
    ] = Path("benchmarks/v01_baseline_rollouts.jsonl"),
) -> None:
    """Run zero-shot baseline evaluation using a local Hugging Face coder model."""
    run_baseline_eval(
        corpus_path,
        model_id=model_id,
        adapter_path=adapter_path,
        device=device,
        max_new_tokens=max_new_tokens,
        report_path=report_path,
        rollouts_path=rollouts_path,
    )
    typer.echo(f"Saved report to {report_path} and rollouts to {rollouts_path}")


@app.command("mine")
def mine_corpus(
    local_dir: Annotated[
        Path | None,
        typer.Option("--local-dir", help="Local directory / cloned repo of .py and .ipynb files."),
    ] = None,
    hf_dataset: Annotated[
        str | None,
        typer.Option(
            "--hf-dataset",
            help="Hugging Face dataset to stream (e.g. codeparrot/github-jupyter).",
        ),
    ] = None,
    scan_limit: Annotated[
        int,
        typer.Option("--scan-limit", help="Max matching notebooks/files to inspect before stopping."),
    ] = 400,
    max_raw_stream: Annotated[
        int,
        typer.Option("--max-raw-stream", help="Max raw HF dataset rows to stream while filtering."),
    ] = 20_000,
    max_accepted: Annotated[
        int,
        typer.Option("--max-accepted", help="Stop after validating this many tasks."),
    ] = 100,
    max_per_repo: Annotated[
        int,
        typer.Option("--max-per-repo", help="Maximum validated tasks accepted from any single repo."),
    ] = 3,
    min_baseline_ms: Annotated[
        float,
        typer.Option("--min-ms", help="Minimum baseline ms required after scale calibration."),
    ] = 15.0,
    output_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Directory to write train/val/held_out JSONL files."),
    ] = Path("corpus/mined"),
) -> None:
    """Mine slow Python/Pandas functions from real OSS sources and validate in sandbox."""
    if local_dir is None and hf_dataset is None:
        typer.echo("Provide either --local-dir or --hf-dataset.")
        raise typer.Exit(code=1)

    snippets = (
        iter_local_sources(local_dir)
        if local_dir is not None
        else iter_hf_jupyter_sources(
            dataset_name=hf_dataset or "",
            limit=scan_limit,
            max_raw_stream=max_raw_stream,
        )
    )
    accepted, stats = run_mining_pipeline(
        snippets,
        output_dir=output_dir,
        max_accepted=max_accepted,
        max_per_repo=max_per_repo,
        min_baseline_ms=min_baseline_ms,
    )
    typer.echo(
        f"Mined {len(accepted)} validated tasks from {stats.snippets_scanned} snippets "
        f"(ast={stats.ast_candidates_found}, unique={stats.unique_ast_candidates}, "
        f"schemas={stats.schema_inferred}, splits={stats.accepted_by_split})"
    )


@app.command("gen-synth")
def gen_synth(
    count_per_category: Annotated[
        int,
        typer.Option("--per-cat", help="Tasks generated per optimization category."),
    ] = 25,
    split: Annotated[
        str,
        typer.Option("--split", help="Target split: train or val."),
    ] = "train",
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for procedural generation."),
    ] = 777,
    output_path: Annotated[
        Path,
        typer.Option("--out", help="Output JSONL path."),
    ] = Path("corpus/synth/train.jsonl"),
) -> None:
    """Generate parameterized procedural slow/fast tasks across all 6 categories."""
    tasks = generate_procedural_tasks(
        count_per_category=count_per_category,
        seed=seed,
        split=split,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task.to_dict()) + "\n")
    typer.echo(f"Generated {len(tasks)} procedural tasks -> {output_path}")


@app.command("build-dataset")
def build_dataset(
    mined_dir: Annotated[Path, typer.Option("--mined-dir")] = Path("corpus/mined"),
    synth_dir: Annotated[Path, typer.Option("--synth-dir")] = Path("corpus/synth"),
    output_dir: Annotated[Path, typer.Option("--out-dir")] = Path("corpus/v02"),
) -> None:
    """Merge mined OSS and procedural tasks with deduplication and held_out leak audit."""
    report = build_merged_dataset(
        mined_dir=mined_dir,
        synth_dir=synth_dir,
        output_dir=output_dir,
    )
    typer.echo(
        f"Built dataset -> {output_dir}: splits={report.counts_by_split} | "
        f"dropped_dups={report.dropped_duplicates} | leak_overlap={report.leak_overlap_count}"
    )
    typer.echo(f"Sources: {report.counts_by_source}")
    typer.echo(f"Categories: {report.counts_by_category}")
    if report.leak_overlap_count > 0:
        raise typer.Exit(code=1)


@app.command("build-sft")
def build_sft(
    corpus_path: Annotated[Path, typer.Argument(help="Input TaskSpec JSONL.")],
    output_path: Annotated[Path, typer.Argument(help="Output SFT chat JSONL.")],
    verify: Annotated[bool, typer.Option("--verify/--no-verify")] = True,
    min_speedup: Annotated[float, typer.Option("--min-speedup")] = 1.2,
) -> None:
    """Build verified SFT (slow -> fast) training pairs."""
    count = build_sft_dataset(
        corpus_path,
        output_path,
        verify=verify,
        min_speedup=min_speedup,
    )
    typer.echo(f"Wrote {count} verified SFT records -> {output_path}")


@app.command("precompute-refs")
def precompute_refs(
    corpus_path: Annotated[Path, typer.Argument(help="Input TaskSpec JSONL.")],
    output_dir: Annotated[Path, typer.Option("--out-dir")] = Path("cache/refs"),
) -> None:
    """Pre-compute and cache ReferenceBundles so GRPO skips re-running slow loops."""
    out_file = precompute_ref_cache(corpus_path, output_dir)
    typer.echo(f"Saved reference cache -> {out_file}")


@app.command("train-sft")
def train_sft(
    sft_jsonl: Annotated[Path, typer.Argument(help="Input SFT JSONL file.")],
    output_dir: Annotated[Path, typer.Argument(help="Output directory for LoRA checkpoints.")],
    base_model: Annotated[
        str, typer.Option("--model")
    ] = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    epochs: Annotated[int, typer.Option("--epochs")] = 2,
    max_steps: Annotated[int, typer.Option("--max-steps")] = -1,
    learning_rate: Annotated[float, typer.Option("--lr")] = 2e-4,
    batch_size: Annotated[int, typer.Option("--batch-size")] = 2,
    grad_accum: Annotated[int, typer.Option("--grad-accum")] = 8,
    merge_out: Annotated[Path | None, typer.Option("--merge-out")] = None,
) -> None:
    """Run LoRA SFT warmup on verified pairs."""
    from vecopt.training.sft_train import run_sft_training

    saved = run_sft_training(
        sft_jsonl,
        output_dir,
        base_model=base_model,
        epochs=epochs,
        max_steps=max_steps,
        learning_rate=learning_rate,
        batch_size=batch_size,
        grad_accum=grad_accum,
        merge_output_dir=merge_out,
    )
    typer.echo(f"SFT training finished -> {saved}")


@app.command("train-grpo")
def train_grpo(
    corpus_path: Annotated[Path, typer.Argument(help="Training TaskSpec JSONL file.")],
    output_dir: Annotated[Path, typer.Argument(help="Output directory for GRPO checkpoints.")],
    model_path_or_id: Annotated[
        str, typer.Option("--model")
    ] = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    ref_cache: Annotated[Path | None, typer.Option("--ref-cache")] = None,
    max_steps: Annotated[int, typer.Option("--max-steps")] = 200,
    num_generations: Annotated[int, typer.Option("--num-generations")] = 4,
    beta: Annotated[float, typer.Option("--beta")] = 0.04,
    max_completion_length: Annotated[int, typer.Option("--max-completion-length")] = 768,
    save_steps: Annotated[int, typer.Option("--save-steps")] = 50,
) -> None:
    """Run GRPO RL training against deterministic sandbox rewards."""
    from vecopt.training.grpo_train import run_grpo_training

    saved = run_grpo_training(
        corpus_path,
        output_dir,
        model_path_or_id=model_path_or_id,
        ref_cache_file=ref_cache,
        max_steps=max_steps,
        num_generations=num_generations,
        beta=beta,
        max_completion_length=max_completion_length,
        save_steps=save_steps,
    )
    typer.echo(f"GRPO training finished -> {saved}")


if __name__ == "__main__":
    app()
