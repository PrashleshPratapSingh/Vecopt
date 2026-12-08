"""Prompt formatting, code extraction, and aggregate benchmark metrics."""

from __future__ import annotations

import math
import re
from typing import Any

from vecopt.schemas import SandboxResult, TaskSpec

SYSTEM_PROMPT = """You are a senior Python performance engineer.
Rewrite the provided slow Python/Pandas function into fast, vectorized NumPy and/or Polars code (or vectorized Pandas ops where faster) while preserving 100% mathematical equivalence.

Strict rules:
1. Keep the exact entrypoint function name, argument names, return type, column names, and column order.
2. Handle all edge cases faithfully: empty 0-row DataFrames, 1-row DataFrames, NaN/None null propagation, zeros, negatives, duplicates, and extreme bounds.
3. Respect the index & ordering contract:
   - Do not mutate the caller's input DataFrame in place (copy if needed).
   - When check_index=True and ordered=True, preserve the exact input DataFrame index.
   - When io_contract='pandas_df', you MUST return a pandas.DataFrame (never a Polars DataFrame or LazyFrame).
4. Only import from allowed libraries: numpy, pandas, polars, pyarrow, math, re, collections, itertools, functools, datetime, typing, statistics.
5. Output ONLY a single ```python ... ``` code block containing all required imports and the complete rewritten function(s). No explanation."""

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _format_schema_summary(input_schema: dict[str, Any]) -> str:
    """Format TaskSpec.input_schema into concise readable lines for the prompt."""
    lines: list[str] = []
    for arg_name, arg_spec in input_schema.items():
        arg_type = arg_spec.get("type", "unknown")
        if arg_type == "dataframe":
            lines.append(f"- `{arg_name}`: pandas.DataFrame with columns:")
            for col_name, col_spec in arg_spec.get("columns", {}).items():
                dtype = col_spec.get("dtype", "any")
                nullable = col_spec.get("nullable", False)
                extras: list[str] = [f"dtype={dtype}", f"nullable={nullable}"]
                if "min" in col_spec and "max" in col_spec:
                    extras.append(f"range=[{col_spec['min']}, {col_spec['max']}]")
                if "values" in col_spec:
                    extras.append(f"values={col_spec['values']}")
                lines.append(f"  - `{col_name}` ({', '.join(extras)})")
        else:
            lines.append(f"- `{arg_name}`: {arg_spec}")
    return "\n".join(lines)


def build_task_prompt(task: TaskSpec) -> str:
    """Build the user prompt describing the slow function and its exact contract."""
    schema_text = _format_schema_summary(task.input_schema)
    return (
        f"Optimize `{task.entrypoint}` for speed and memory without changing any behavior.\n\n"
        f"Contract:\n"
        f"- io_contract: `{task.io_contract}`\n"
        f"- ordered: `{task.ordered}`\n"
        f"- check_index: `{task.check_index}`\n"
        f"- float tolerance: rtol={task.float_rtol}, atol={task.float_atol}\n\n"
        f"Input schema:\n{schema_text}\n\n"
        f"Slow code:\n```python\n{task.slow_code.strip()}\n```"
    )


def extract_python_code(raw_output: str) -> str:
    """Extract Python source code from a model completion."""
    matches = _CODE_FENCE_RE.findall(raw_output)
    if matches:
        # Prefer the longest fenced block in case the model included a short scratch snippet.
        best = max(matches, key=len)
        return best.strip()

    stripped = raw_output.strip()
    for idx, line in enumerate(stripped.splitlines()):
        if line.startswith(("import ", "from ", "def ")):
            return "\n".join(stripped.splitlines()[idx:]).strip()
    return stripped


def geometric_mean_speedup(results: list[SandboxResult], *, safe_fallback: bool = True) -> float:
    """Compute geometric-mean speedup across results.

    When safe_fallback=True, failing or slower (<1.0x) candidates fall back to 1.0x.
    When safe_fallback=False, compute only across passing results (or 1.0 if none passed).
    """
    if not results:
        return 1.0

    values: list[float] = []
    for res in results:
        if res.all_passed and res.speedup is not None and res.speedup > 0.0:
            values.append(max(res.speedup, 1.0) if safe_fallback else res.speedup)
        elif safe_fallback:
            values.append(1.0)

    if not values:
        return 1.0
    log_sum = sum(math.log(v) for v in values)
    return math.exp(log_sum / len(values))
