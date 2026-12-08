"""Pre-compute and load deterministic ReferenceBundles for fast GRPO reward evaluation."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vecopt.fuzz import generate_fast_cases, generate_scale_case
from vecopt.sandbox import SandboxSession, compute_reference_bundle
from vecopt.schemas import ReferenceBundle, TaskSpec, load_tasks_jsonl


@dataclass(slots=True)
class CachedTaskEval:
    """Self-contained cached reference inputs/outputs needed to score candidate rewrites."""

    task: TaskSpec
    case_names: list[str]
    fast_cases: list[dict[str, Any]]
    scale_case: dict[str, Any]
    bundle: ReferenceBundle


def precompute_ref_cache(
    corpus_path: Path,
    cache_dir: Path,
    *,
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> Path:
    """Compute and pickle ReferenceBundles once per task so GRPO never re-runs slow loops."""
    tasks = load_tasks_jsonl(corpus_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, CachedTaskEval] = {}

    with SandboxSession() as session:
        for task in tasks:
            names, fast_cases = generate_fast_cases(task.input_schema)
            scale_case = generate_scale_case(task.input_schema, task.scale_rows)
            bundle = compute_reference_bundle(
                task,
                fast_cases,
                scale_case,
                case_names=names,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
                session=session,
            )
            index[task.task_id] = CachedTaskEval(
                task=task,
                case_names=names,
                fast_cases=fast_cases,
                scale_case=scale_case,
                bundle=bundle,
            )

    out_file = cache_dir / f"{corpus_path.stem}_refs.pkl"
    with out_file.open("wb") as handle:
        pickle.dump(index, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return out_file


def load_ref_cache(cache_file: Path) -> dict[str, CachedTaskEval]:
    """Load pre-computed ReferenceBundles from disk."""
    with cache_file.open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict inside {cache_file}, got {type(data).__name__}")
    return data
