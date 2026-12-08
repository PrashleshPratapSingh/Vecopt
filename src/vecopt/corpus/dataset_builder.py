"""Merge mined and procedural task corpora with strict deduplication and leak audits."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from vecopt.schemas import TaskSpec, load_tasks_jsonl


@dataclass(slots=True)
class AuditReport:
    """Summary of merged dataset counts and leak verification."""

    counts_by_split: dict[str, int] = field(default_factory=dict)
    counts_by_source: dict[str, int] = field(default_factory=dict)
    counts_by_category: dict[str, int] = field(default_factory=dict)
    dropped_duplicates: int = 0
    leak_overlap_count: int = 0


def _code_fingerprint(slow_code: str) -> str:
    normalized = "\n".join(line.strip() for line in slow_code.splitlines() if line.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _load_optional(path: Path) -> list[TaskSpec]:
    if not path.exists():
        return []
    return load_tasks_jsonl(path)


def build_merged_dataset(
    *,
    mined_dir: Path = Path("corpus/mined"),
    synth_dir: Path = Path("corpus/synth"),
    seed_dev_path: Path | None = Path("corpus/seed_dev/tasks.jsonl"),
    output_dir: Path = Path("corpus/v02"),
) -> AuditReport:
    """Combine mined and synthetic corpora while keeping held_out leak-free and clean."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = AuditReport()
    seen_fingerprints: set[str] = set()
    by_split: dict[str, list[TaskSpec]] = {"train": [], "val": [], "held_out": []}

    mined_held = _load_optional(mined_dir / "held_out.jsonl")
    mined_val = _load_optional(mined_dir / "val.jsonl")
    mined_train = _load_optional(mined_dir / "train.jsonl")

    # If small mining pass didn't hit a held_out repo bucket yet, hold out whole repos cleanly.
    if not mined_held and mined_train:
        repos = sorted({t.repo or t.task_id for t in mined_train})
        hold_count = max(1, len(repos) // 5)
        held_repos = set(repos[:hold_count])
        mined_held = [t for t in mined_train if (t.repo or t.task_id) in held_repos]
        mined_train = [t for t in mined_train if (t.repo or t.task_id) not in held_repos]

    # Prioritize held_out real OSS tasks first so their fingerprints cannot ever enter train.
    raw_order: list[tuple[str, list[TaskSpec]]] = [
        ("held_out", mined_held),
        ("val", mined_val + _load_optional(synth_dir / "val.jsonl")),
        (
            "train",
            mined_train
            + _load_optional(synth_dir / "train.jsonl")
            + (_load_optional(seed_dev_path) if seed_dev_path is not None else []),
        ),
    ]

    src_counter: Counter[str] = Counter()
    cat_counter: Counter[str] = Counter()

    for target_split, items in raw_order:
        for task in items:
            fp = _code_fingerprint(task.slow_code)
            if fp in seen_fingerprints:
                report.dropped_duplicates += 1
                continue
            seen_fingerprints.add(fp)
            task.split = target_split
            by_split[target_split].append(task)
            src_counter[task.source] += 1
            cat_counter[task.category] += 1

    # Explicit post-merge leak check across splits
    held_fps = {_code_fingerprint(t.slow_code) for t in by_split["held_out"]}
    train_fps = {_code_fingerprint(t.slow_code) for t in by_split["train"]}
    val_fps = {_code_fingerprint(t.slow_code) for t in by_split["val"]}
    report.leak_overlap_count = len(held_fps & (train_fps | val_fps))

    for split, items in by_split.items():
        out_path = output_dir / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item.to_dict()) + "\n")
        report.counts_by_split[split] = len(items)

    report.counts_by_source = dict(src_counter)
    report.counts_by_category = dict(sorted(cat_counter.items()))
    return report
