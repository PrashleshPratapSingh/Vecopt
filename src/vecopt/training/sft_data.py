"""Build verified SFT warmup datasets matching vecopt's exact prompt and fence format."""

from __future__ import annotations

import json
from pathlib import Path

from vecopt.eval.prompts import SYSTEM_PROMPT, build_task_prompt
from vecopt.fuzz import generate_fast_cases, generate_scale_case
from vecopt.sandbox import SandboxSession, compute_reference_bundle, evaluate_candidate
from vecopt.schemas import load_tasks_jsonl


def build_sft_dataset(
    corpus_path: Path,
    output_path: Path,
    *,
    verify: bool = True,
    min_speedup: float = 1.2,
) -> int:
    """Create chat-formatted SFT JSONL pairs from tasks having reference_fast_code."""
    tasks = [t for t in load_tasks_jsonl(corpus_path) if t.reference_fast_code]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with output_path.open("w", encoding="utf-8") as handle:
        if not tasks:
            return 0
        with SandboxSession() as session:
            for task in tasks:
                fast_code = task.reference_fast_code
                assert fast_code is not None
                speedup: float | None = None

                if verify:
                    names, fast_cases = generate_fast_cases(task.input_schema)
                    scale_case = generate_scale_case(task.input_schema, task.scale_rows)
                    bundle = compute_reference_bundle(
                        task,
                        fast_cases,
                        scale_case,
                        case_names=names,
                        warmup_runs=1,
                        timed_runs=3,
                        session=session,
                    )
                    res = evaluate_candidate(
                        task,
                        fast_code,
                        bundle,
                        fast_cases,
                        scale_case,
                        warmup_runs=1,
                        timed_runs=3,
                        session=session,
                    )
                    if not res.all_passed or (res.speedup or 0.0) < min_speedup:
                        continue
                    speedup = res.speedup

                record = {
                    "task_id": task.task_id,
                    "category": task.category,
                    "speedup": speedup,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": build_task_prompt(task)},
                        {"role": "assistant", "content": f"```python\n{fast_code.strip()}\n```"},
                    ],
                }
                handle.write(json.dumps(record) + "\n")
                written += 1
    return written
