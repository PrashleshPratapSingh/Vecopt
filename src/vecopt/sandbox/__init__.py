"""Isolated execution sandbox, AST guard, equivalence checks, and micro-benchmarker."""

from vecopt.sandbox.ast_guard import AstCheckResult, check_candidate_ast
from vecopt.sandbox.benchmarker import (
    SandboxSession,
    compute_reference_bundle,
    evaluate_candidate,
)
from vecopt.sandbox.equivalence import EquivalenceResult, check_outputs_equivalent

__all__ = [
    "AstCheckResult",
    "EquivalenceResult",
    "SandboxSession",
    "check_candidate_ast",
    "check_outputs_equivalent",
    "compute_reference_bundle",
    "evaluate_candidate",
]
