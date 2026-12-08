"""Deterministic reward function ensuring correctness strictly dominates speed."""

from __future__ import annotations

import math

from vecopt.schemas import RewardBreakdown, SandboxResult


def compute_reward(result: SandboxResult) -> RewardBreakdown:
    """Compute bounded GRPO reward from a SandboxResult.

    Hierarchy:
    - Syntax / AST / Sandbox crash: -2.0
    - Timeout: -1.5
    - Partial edge-case failure: -1.0 + 0.5 * pass_fraction  (in [-1.0, -0.5))
    - All tests pass, slower than baseline (speedup < 1.0): +0.2
    - All tests pass, faster (speedup >= 1.0): 0.5 + min(log2(speedup), 4.0) + mem_bonus
    """
    if not result.syntax_valid or not result.ast_valid:
        return RewardBreakdown(
            total_reward=-2.0,
            correctness_score=-2.0,
            speed_score=0.0,
            memory_bonus=0.0,
            reason=result.error_type or "ASTOrSyntaxViolation",
        )

    if result.error_type == "Timeout":
        return RewardBreakdown(
            total_reward=-1.5,
            correctness_score=-1.5,
            speed_score=0.0,
            memory_bonus=0.0,
            reason="Timeout",
        )

    if not result.all_passed:
        total = max(result.total_cases, 1)
        pass_fraction = result.passed_cases / total
        corr = -1.0 + 0.5 * pass_fraction
        return RewardBreakdown(
            total_reward=corr,
            correctness_score=corr,
            speed_score=0.0,
            memory_bonus=0.0,
            reason=result.error_type or "EquivalenceFailure",
        )

    speedup = result.speedup if result.speedup is not None else 1.0
    if speedup < 1.0:
        return RewardBreakdown(
            total_reward=0.2,
            correctness_score=0.2,
            speed_score=0.0,
            memory_bonus=0.0,
            reason="PassedButSlower",
        )

    speed_score = min(math.log2(max(speedup, 1.0)), 4.0)
    memory_bonus = 0.0
    if (
        result.baseline_peak_mb is not None
        and result.candidate_peak_mb is not None
        and result.baseline_peak_mb > 0.0
        and result.candidate_peak_mb < result.baseline_peak_mb
    ):
        reduction = 1.0 - (result.candidate_peak_mb / result.baseline_peak_mb)
        memory_bonus = round(min(max(reduction, 0.0), 1.0) * 0.3, 4)

    total_reward = 0.5 + speed_score + memory_bonus
    return RewardBreakdown(
        total_reward=total_reward,
        correctness_score=0.5,
        speed_score=speed_score,
        memory_bonus=memory_bonus,
        reason="PassedAndFaster",
    )
