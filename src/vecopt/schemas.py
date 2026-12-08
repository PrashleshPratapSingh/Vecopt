"""Canonical data contracts shared across vecopt sandbox, fuzzing, rewards, and eval."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class TaskSpec:
    """Definition of a single optimization task and its equivalence contract."""

    task_id: str
    category: str
    entrypoint: str
    slow_code: str
    input_schema: dict[str, Any]
    io_contract: str = "pandas_df"
    ordered: bool = True
    check_index: bool = True
    strict_dtype: bool = False
    float_rtol: float = 1e-5
    float_atol: float = 1e-6
    scale_rows: int = 100_000
    split: str = "seed_dev"
    source: str = "manual"
    repo: str | None = None
    license: str | None = None
    description: str = ""
    reference_fast_code: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        """Build a TaskSpec from a parsed JSON object."""
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return asdict(self)


@dataclass(slots=True)
class SandboxResult:
    """Structured outcome from AST validation, edge-case fuzzing, and scale timing."""

    ast_valid: bool
    syntax_valid: bool
    passed_cases: int
    total_cases: int
    all_passed: bool
    baseline_ms: float | None = None
    candidate_ms: float | None = None
    speedup: float | None = None
    baseline_peak_mb: float | None = None
    candidate_peak_mb: float | None = None
    error_type: str | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return asdict(self)


@dataclass(slots=True)
class RewardBreakdown:
    """Decomposed scalar reward used for GRPO diagnostics and logging."""

    total_reward: float
    correctness_score: float
    speed_score: float
    memory_bonus: float
    reason: str


@dataclass(slots=True)
class ReferenceBundle:
    """Cached reference outputs and baseline timings for a TaskSpec."""

    task_id: str
    fast_outputs: list[Any]
    scale_output: Any
    baseline_ms: float
    baseline_peak_mb: float
    case_names: list[str] = field(default_factory=list)


def load_tasks_jsonl(path: Path) -> list[TaskSpec]:
    """Load TaskSpec records from a JSONL file."""
    tasks: list[TaskSpec] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                tasks.append(TaskSpec.from_dict(json.loads(stripped)))
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(f"Invalid TaskSpec at {path}:{line_no}: {exc}") from exc
    return tasks
