"""Corpus generation, validation, deduplication, and leak-audited dataset merging."""

from vecopt.corpus.dataset_builder import AuditReport, build_merged_dataset
from vecopt.corpus.synth_factory import generate_procedural_tasks

__all__ = [
    "AuditReport",
    "build_merged_dataset",
    "generate_procedural_tasks",
]
