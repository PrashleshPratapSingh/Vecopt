"""Tests for procedural task generation, dataset merging/leak audit, SFT pairs, and ref cache."""

import json
from pathlib import Path

import pytest

from vecopt.corpus import build_merged_dataset, generate_procedural_tasks
from vecopt.fuzz import generate_fast_cases, generate_scale_case
from vecopt.sandbox import SandboxSession, compute_reference_bundle, evaluate_candidate
from vecopt.schemas import load_tasks_jsonl
from vecopt.training.ref_cache import load_ref_cache, precompute_ref_cache
from vecopt.training.sft_data import build_sft_dataset


def test_procedural_tasks_all_6_categories_verify_and_speed_up() -> None:
    tasks = generate_procedural_tasks(count_per_category=1, seed=123, split="train")
    assert len(tasks) == 6
    assert len({t.category for t in tasks}) == 6

    with SandboxSession() as session:
        for task in tasks:
            assert task.reference_fast_code is not None
            names, fast_cases = generate_fast_cases(task.input_schema, base_seed=55)
            scale_case = generate_scale_case(task.input_schema, n_rows=task.scale_rows)
            bundle = compute_reference_bundle(
                task,
                fast_cases,
                scale_case,
                case_names=names,
                warmup_runs=1,
                timed_runs=2,
                session=session,
            )
            res = evaluate_candidate(
                task,
                task.reference_fast_code,
                bundle,
                fast_cases,
                scale_case,
                warmup_runs=1,
                timed_runs=2,
                session=session,
            )
            assert res.all_passed is True, f"{task.task_id}: {res.error_detail}"
            assert res.speedup is not None and res.speedup > 1.2


def test_dataset_merger_prevents_held_out_leakage(tmp_path: Path) -> None:
    mined_dir = tmp_path / "mined"
    synth_dir = tmp_path / "synth"
    out_dir = tmp_path / "merged"
    mined_dir.mkdir()
    synth_dir.mkdir()

    held_tasks = generate_procedural_tasks(count_per_category=1, seed=1, split="held_out")[:2]
    held_tasks[0].source = "hf:codeparrot/github-jupyter"
    held_tasks[1].source = "hf:codeparrot/github-jupyter"
    # Duplicate one held_out slow_code into synth train to verify deduplication stops leakage.
    train_tasks = [held_tasks[0]] + generate_procedural_tasks(count_per_category=1, seed=9, split="train")[:2]

    (mined_dir / "held_out.jsonl").write_text(
        "\n".join(json.dumps(t.to_dict()) for t in held_tasks) + "\n", encoding="utf-8"
    )
    (synth_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(t.to_dict()) for t in train_tasks) + "\n", encoding="utf-8"
    )

    report = build_merged_dataset(
        mined_dir=mined_dir,
        synth_dir=synth_dir,
        seed_dev_path=None,
        output_dir=out_dir,
    )
    assert report.leak_overlap_count == 0
    assert report.dropped_duplicates == 1
    assert report.counts_by_split["held_out"] == 2
    assert report.counts_by_split["train"] == 2


def test_dataset_merger_holds_out_whole_repos_when_mined_held_out_empty(tmp_path: Path) -> None:
    mined_dir = tmp_path / "mined"
    synth_dir = tmp_path / "synth"
    out_dir = tmp_path / "merged"
    mined_dir.mkdir()
    synth_dir.mkdir()

    # Build distinct mined tasks across multiple repos with no mined held_out.jsonl.
    sample = generate_procedural_tasks(count_per_category=1, seed=17, split="train")[:6]
    repos = ["org/alpha", "org/alpha", "org/beta", "org/gamma", "org/delta", "org/epsilon"]
    for task, repo in zip(sample, repos, strict=True):
        task.source = "hf:codeparrot/github-jupyter"
        task.repo = repo

    (mined_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(t.to_dict()) for t in sample) + "\n", encoding="utf-8"
    )

    report = build_merged_dataset(
        mined_dir=mined_dir,
        synth_dir=synth_dir,
        seed_dev_path=None,
        output_dir=out_dir,
    )
    held_tasks = load_tasks_jsonl(out_dir / "held_out.jsonl")
    train_tasks = load_tasks_jsonl(out_dir / "train.jsonl")
    held_repos = {t.repo for t in held_tasks}
    train_repos = {t.repo for t in train_tasks}

    assert report.leak_overlap_count == 0
    assert report.counts_by_split["held_out"] == len(held_tasks) > 0
    assert report.counts_by_split["train"] == len(train_tasks) > 0
    assert held_repos.isdisjoint(train_repos)
    assert held_repos == {"org/alpha"}
    assert len(held_tasks) == 2


def test_build_sft_and_precompute_ref_cache(tmp_path: Path) -> None:
    corpus_file = tmp_path / "mini.jsonl"
    tasks = generate_procedural_tasks(count_per_category=1, seed=42, split="train")[:2]
    corpus_file.write_text(
        "\n".join(json.dumps(t.to_dict()) for t in tasks) + "\n", encoding="utf-8"
    )

    sft_out = tmp_path / "sft.jsonl"
    written = build_sft_dataset(corpus_file, sft_out, verify=True, min_speedup=1.2)
    assert written == 2
    rows = [json.loads(line) for line in sft_out.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 2
    assert rows[0]["messages"][0]["role"] == "system"
    assert "```python" in rows[0]["messages"][2]["content"]

    cache_file = precompute_ref_cache(corpus_file, tmp_path / "refs", warmup_runs=0, timed_runs=1)
    loaded = load_ref_cache(cache_file)
    assert set(loaded.keys()) == {t.task_id for t in load_tasks_jsonl(corpus_file)}


def test_resolve_compute_dtype_requires_ampere_for_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from vecopt.training.utils import resolve_compute_dtype

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args: (7, 5))
    dev_t4, dtype_t4, bf16_t4, fp16_t4 = resolve_compute_dtype("auto")
    assert (dev_t4, dtype_t4, bf16_t4, fp16_t4) == ("cuda", torch.float16, False, True)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_args: (8, 6))
    dev_amp, dtype_amp, bf16_amp, fp16_amp = resolve_compute_dtype("auto")
    assert (dev_amp, dtype_amp, bf16_amp, fp16_amp) == ("cuda", torch.bfloat16, True, False)

    dev_cpu, dtype_cpu, bf16_cpu, fp16_cpu = resolve_compute_dtype("cpu")
    assert (dev_cpu, dtype_cpu, bf16_cpu, fp16_cpu) == ("cpu", torch.float32, False, False)
