"""End-to-end OSS mining validation, scale calibration, dedup, and repo splitting."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vecopt.fuzz import generate_fast_cases, generate_scale_case
from vecopt.miner.ast_extractor import MinedCandidate, extract_candidates_from_source
from vecopt.miner.schema_inferrer import infer_task_spec
from vecopt.miner.sources import SourceSnippet
from vecopt.sandbox import SandboxSession, compute_reference_bundle
from vecopt.schemas import TaskSpec


@dataclass(slots=True)
class MiningStats:
    """Counters tracking attrition across every stage of OSS code mining."""

    snippets_scanned: int = 0
    ast_candidates_found: int = 0
    unique_ast_candidates: int = 0
    schema_inferred: int = 0
    sandbox_validated: int = 0
    rejected_too_fast: int = 0
    rejected_runtime_error: int = 0
    accepted_by_split: dict[str, int] = field(
        default_factory=lambda: {"train": 0, "val": 0, "held_out": 0}
    )


def assign_repo_split(repo_name: str) -> str:
    """Deterministically assign split by source repository to avoid cross-split leakage."""
    bucket = int(hashlib.sha256(repo_name.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 15:
        return "held_out"
    if bucket < 25:
        return "val"
    return "train"


def _infer_io_contract_from_output(output: Any) -> str | None:
    if isinstance(output, pd.DataFrame):
        return "pandas_df"
    if isinstance(output, pd.Series):
        return "pandas_series"
    if isinstance(output, np.ndarray):
        return "numpy_array"
    if isinstance(output, (int, float, bool, str, np.number)):
        return "scalar"
    return None


def _calibrate_scale_rows(category: str, probe_rows: int, probe_ms: float) -> int:
    """Target ~150 ms baseline runtime so timing sits well above OS scheduler noise."""
    target_ms = 150.0
    ratio = target_ms / max(probe_ms, 0.25)
    if category == "03_concat_loop":
        # Quadratic scaling: O(N^2) requires sqrt scaling to prevent runaway timeouts.
        scaled = int(probe_rows * math.sqrt(ratio))
        return max(300, min(scaled, 2_500))
    scaled = int(probe_rows * ratio)
    return max(1_000, min(scaled, 100_000))


def _validate_and_calibrate_task(
    task: TaskSpec,
    session: SandboxSession,
    *,
    min_baseline_ms: float,
    probe_rows: int = 1_000,
) -> TaskSpec | None:
    """Verify slow_code runs cleanly across edge fuzzing and has enough scale runtime."""
    names, fast_cases = generate_fast_cases(task.input_schema)
    probe_case = generate_scale_case(task.input_schema, n_rows=probe_rows)
    try:
        probe_bundle = compute_reference_bundle(
            task,
            fast_cases,
            probe_case,
            case_names=names,
            warmup_runs=0,
            timed_runs=1,
            timeout_s=8.0,
            session=session,
        )
    except Exception:  # noqa: BLE001 - reject mined OSS functions that crash on edge inputs
        return None

    detected_contract = _infer_io_contract_from_output(probe_bundle.scale_output)
    if detected_contract is None:
        return None
    task.io_contract = detected_contract

    calibrated_rows = _calibrate_scale_rows(
        task.category, probe_rows, probe_bundle.baseline_ms
    )
    task.scale_rows = calibrated_rows

    scale_case = generate_scale_case(task.input_schema, n_rows=calibrated_rows)
    try:
        final_bundle = compute_reference_bundle(
            task,
            fast_cases,
            scale_case,
            case_names=names,
            warmup_runs=1,
            timed_runs=3,
            timeout_s=15.0,
            session=session,
        )
    except Exception:  # noqa: BLE001 - reject if scale execution fails or times out
        return None

    if final_bundle.baseline_ms < min_baseline_ms:
        return None
    return task


def run_mining_pipeline(
    snippets: Iterable[SourceSnippet],
    *,
    output_dir: Path,
    max_accepted: int = 200,
    max_per_repo: int = 3,
    min_baseline_ms: float = 15.0,
) -> tuple[list[TaskSpec], MiningStats]:
    """Extract, infer schemas, deduplicate, validate, and write mined tasks by repo split."""
    stats = MiningStats()
    seen_hashes: set[str] = set()
    repo_counts: Counter[str] = Counter()
    accepted: list[TaskSpec] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    split_handles = {
        split: (output_dir / f"{split}.jsonl").open("w", encoding="utf-8")
        for split in ("train", "val", "held_out")
    }

    try:
        with SandboxSession() as session:
            for snippet in snippets:
                if len(accepted) >= max_accepted:
                    break
                if repo_counts[snippet.repo] >= max_per_repo:
                    continue

                stats.snippets_scanned += 1
                extracted: list[MinedCandidate] = extract_candidates_from_source(snippet)
                stats.ast_candidates_found += len(extracted)

                for cand in extracted:
                    if len(accepted) >= max_accepted:
                        break
                    if repo_counts[cand.source.repo] >= max_per_repo:
                        break
                    if cand.ast_hash in seen_hashes:
                        continue
                    seen_hashes.add(cand.ast_hash)
                    stats.unique_ast_candidates += 1

                    split = assign_repo_split(cand.source.repo)
                    task_id = f"oss_{cand.category[:2]}_{cand.entrypoint}_{cand.ast_hash[:6]}"
                    spec = infer_task_spec(cand, task_id=task_id, split=split)
                    if spec is None:
                        continue
                    stats.schema_inferred += 1

                    validated = _validate_and_calibrate_task(
                        spec,
                        session,
                        min_baseline_ms=min_baseline_ms,
                    )
                    if validated is None:
                        stats.rejected_runtime_error += 1
                        continue

                    stats.sandbox_validated += 1
                    stats.accepted_by_split[split] += 1
                    repo_counts[cand.source.repo] += 1
                    accepted.append(validated)
                    split_handles[split].write(json.dumps(validated.to_dict()) + "\n")
                    split_handles[split].flush()
    finally:
        for handle in split_handles.values():
            handle.close()

    return accepted, stats
