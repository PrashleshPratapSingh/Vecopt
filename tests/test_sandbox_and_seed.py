"""Integration & adversarial tests against seed_dev tasks and sandbox worker."""

from pathlib import Path

from vecopt.fuzz import generate_fast_cases, generate_scale_case
from vecopt.rewards import compute_reward
from vecopt.sandbox import SandboxSession, compute_reference_bundle, evaluate_candidate
from vecopt.schemas import load_tasks_jsonl

SEED_PATH = Path(__file__).resolve().parents[1] / "corpus" / "seed_dev" / "tasks.jsonl"


def test_all_seed_tasks_verify_and_speed_up() -> None:
    tasks = load_tasks_jsonl(SEED_PATH)
    assert len(tasks) == 12

    with SandboxSession() as session:
        for task in tasks:
            assert task.reference_fast_code is not None
            names, fast_cases = generate_fast_cases(task.input_schema, base_seed=100)
            scale_case = generate_scale_case(task.input_schema, n_rows=task.scale_rows)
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
                task.reference_fast_code,
                bundle,
                fast_cases,
                scale_case,
                warmup_runs=1,
                timed_runs=3,
                session=session,
            )
            assert res.all_passed is True, f"{task.task_id} failed: {res.error_type} {res.error_detail}"
            assert res.speedup is not None and res.speedup > 1.2, (
                f"{task.task_id} expected clear speedup, got {res.speedup}"
            )


def test_adversarial_broken_rewrites_caught() -> None:
    tasks = {t.task_id: t for t in load_tasks_jsonl(SEED_PATH)}
    orders_task = tasks["row_loop_01_orders"]
    names, fast_cases = generate_fast_cases(orders_task.input_schema, base_seed=200)
    scale_case = generate_scale_case(orders_task.input_schema, n_rows=2_000)
    bundle = compute_reference_bundle(
        orders_task,
        fast_cases,
        scale_case,
        case_names=names,
        warmup_runs=0,
        timed_runs=1,
    )

    # 1. Subtle NaN bug: fills missing price/qty with 0.0 instead of preserving NaN
    nan_bug_code = """
import numpy as np
import pandas as pd

def transform(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    paid = out['status'].eq('paid').fillna(False).to_numpy()
    qty = out['qty'].fillna(0.0).to_numpy(dtype=np.float64)
    price = out['price'].fillna(0.0).to_numpy(dtype=np.float64)
    disc = out['discount'].to_numpy(dtype=np.float64)
    out['net_total'] = np.where(paid, qty * price * (1.0 - disc), 0.0)
    return out
"""
    nan_res = evaluate_candidate(orders_task, nan_bug_code, bundle, fast_cases, scale_case)
    assert nan_res.all_passed is False
    assert compute_reward(nan_res).total_reward < 0.0

    # 2. Index drop bug under ordered/check_index contract
    index_bug_code = """
import numpy as np
import pandas as pd

def transform(df: pd.DataFrame) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    paid = out['status'].eq('paid').to_numpy()
    qty = out['qty'].to_numpy(dtype=np.float64)
    price = out['price'].to_numpy(dtype=np.float64)
    disc = out['discount'].to_numpy(dtype=np.float64)
    out['net_total'] = np.where(paid, qty * price * (1.0 - disc), 0.0)
    return out
"""
    idx_res = evaluate_candidate(orders_task, index_bug_code, bundle, fast_cases, scale_case)
    assert idx_res.all_passed is False

    # 3. Forbidden import / escape attempt
    escape_code = """
import os
def transform(df):
    return df
"""
    esc_res = evaluate_candidate(orders_task, escape_code, bundle, fast_cases, scale_case)
    assert esc_res.ast_valid is False
    assert esc_res.error_type == "ASTViolation"
    assert compute_reward(esc_res).total_reward == -2.0

    # 4. Infinite loop timeout
    hang_code = """
def transform(df):
    while True:
        pass
"""
    hang_res = evaluate_candidate(
        orders_task, hang_code, bundle, fast_cases, scale_case, timeout_s=1.0
    )
    assert hang_res.all_passed is False
    assert hang_res.error_type == "Timeout"
    assert compute_reward(hang_res).total_reward == -1.5
