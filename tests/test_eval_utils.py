"""Tests for prompt formatting, code extraction, and geometric-mean metrics."""

from pathlib import Path

from vecopt.eval.prompts import build_task_prompt, extract_python_code, geometric_mean_speedup
from vecopt.schemas import SandboxResult, load_tasks_jsonl


def test_build_prompt_includes_contract_and_schema() -> None:
    tasks = load_tasks_jsonl(Path(__file__).resolve().parents[1] / "corpus" / "seed_dev" / "tasks.jsonl")
    prompt = build_task_prompt(tasks[0])
    assert "transform" in prompt
    assert "io_contract: `pandas_df`" in prompt
    assert "qty" in prompt
    assert "iterrows" in prompt


def test_extract_python_code_from_fences_and_raw() -> None:
    fenced = "Here is the rewrite:\n```python\nimport numpy as np\ndef transform(df):\n    return df\n```\n"
    assert extract_python_code(fenced) == "import numpy as np\ndef transform(df):\n    return df"

    unfenced = "Sure!\nimport pandas as pd\ndef transform(df):\n    return df"
    assert extract_python_code(unfenced) == "import pandas as pd\ndef transform(df):\n    return df"


def test_geometric_mean_speedup_safe_fallback() -> None:
    results = [
        SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=13,
            total_cases=13,
            all_passed=True,
            speedup=4.0,
        ),
        SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=5,
            total_cases=13,
            all_passed=False,
            speedup=None,
        ),
    ]
    assert abs(geometric_mean_speedup(results, safe_fallback=True) - 2.0) < 1e-6
    assert abs(geometric_mean_speedup(results, safe_fallback=False) - 4.0) < 1e-6
