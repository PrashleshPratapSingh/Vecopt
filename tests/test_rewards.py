"""Tests for the bounded GRPO reward hierarchy."""

from vecopt.rewards import compute_reward
from vecopt.schemas import SandboxResult


def test_reward_monotonic_hierarchy() -> None:
    ast_fail = compute_reward(
        SandboxResult(
            ast_valid=False,
            syntax_valid=True,
            passed_cases=0,
            total_cases=13,
            all_passed=False,
            error_type="ASTViolation",
        )
    )
    timeout = compute_reward(
        SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=0,
            total_cases=13,
            all_passed=False,
            error_type="Timeout",
        )
    )
    partial_fail = compute_reward(
        SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=10,
            total_cases=13,
            all_passed=False,
            error_type="AssertionMismatch",
        )
    )
    pass_slower = compute_reward(
        SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=13,
            total_cases=13,
            all_passed=True,
            speedup=0.75,
        )
    )
    pass_2x = compute_reward(
        SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=13,
            total_cases=13,
            all_passed=True,
            speedup=2.0,
            baseline_peak_mb=40.0,
            candidate_peak_mb=20.0,
        )
    )
    pass_100x_capped = compute_reward(
        SandboxResult(
            ast_valid=True,
            syntax_valid=True,
            passed_cases=13,
            total_cases=13,
            all_passed=True,
            speedup=100.0,
            baseline_peak_mb=40.0,
            candidate_peak_mb=40.0,
        )
    )

    assert ast_fail.total_reward < timeout.total_reward < partial_fail.total_reward
    assert partial_fail.total_reward < 0.0 < pass_slower.total_reward < pass_2x.total_reward
    assert pass_2x.total_reward < pass_100x_capped.total_reward
    assert pass_100x_capped.total_reward == 4.5
