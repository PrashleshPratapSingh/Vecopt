# vecopt — Technical Architecture & Execution Sandbox Spec

**Document Owner:** Sandbox & Systems Engineer Hat  
**Design Principle:** Every candidate rewrite is treated as untrusted code and evaluated in two fast-fail stages so broken samples cost milliseconds, not seconds.

---

## 1. System Overview

```text
[TaskSpec JSONL (slow_code + input_schema)]
        |
        v
[Policy Model (Qwen2.5-Coder 1.5B/3B + LoRA)] ---> Generates G=4..8 candidate rewrites
        |
        v  (Parallel CPU worker pool)
[Stage 0: Static AST Security & Format Guard] ---> Fails? Instant reward -2.0 (~0.5 ms)
        |
        v
[Stage 1: Fast Edge-Case Fuzzing (N=0, 1, 50)] -> Fails? Reward -1.0..0.0 (~5-15 ms)
        |
        v  (Only 100% correct candidates reach timing!)
[Stage 2: Micro-Benchmarker (N=100k+, K=5 runs)]-> Measures median time + peak RSS
        |
        v
[Bounded Log-Speedup Reward + Group Norm (GRPO)]-> Updates LoRA weights against ref policy
```

---

## 2. Sandbox Isolation & Anti-Cheat Controls (`src/vecopt/sandbox/`)

RL policies actively exploit weak verification environments. `vecopt` enforces five hard boundaries:

### 2.1 Static AST Allowlist (`ast_guard.py`)
Before any candidate code is compiled or executed, parse its Python AST and reject immediately if it contains:
- Disallowed imports (only explicit allowlist permitted: `math`, `re`, `functools`, `itertools`, `collections`, `datetime`, `typing`, `numpy`, `pandas`, `polars`, `pyarrow`).
- Forbidden builtins or attributes: `eval`, `exec`, `compile`, `open`, `__import__`, `getattr`, `setattr`, `globals`, `locals`, `breakpoint`, `os`, `sys`, `subprocess`, `socket`, `ctypes`, `gc`.
- Monkey-patching or modifying global module state.

### 2.2 Process Isolation (`worker.py`)
- Run reference and candidate evaluations inside fresh worker subprocesses (via `multiprocessing` / `subprocess` worker pool with wall-clock timeout, e.g. `2.0 s` for Stage 1, `8.0 s` for Stage 2).
- On Windows, enforce strict per-job timeout termination (killing runaway child processes cleanly on timeout) and cap child process memory where configured so an accidental `O(N^2)` blowup never crashes the training loop.

### 2.3 In-Place Mutation & Reference Isolation
- Candidate code never runs in the same memory space or shares references with the reference implementation.
- Reference outputs are pre-computed once per task seed (and optionally cached across the $G$ group rollouts!).
- Each candidate receives a fresh deep copy (`copy.deepcopy` / fresh DataFrame construction) so mutating inputs cannot corrupt sibling checks.

---

## 3. Two-Stage Verification & Timing Protocol

### Stage 1: Fast Equivalence Gate (`N <= 50`)
To avoid wasting `500 ms` timing broken code on `100,000` rows:
1. Execute candidate against ~12 deterministic + fuzzed edge-case inputs (`N=0`, `N=1`, nulls, duplicates, boundary floats).
2. Compare output against reference using contract-aware equivalence:
   - Exact shape, column names, and compatible logical dtypes (`int64` vs `int32` or `float64` tolerance configurable per task).
   - Floating-point comparison using `rtol=1e-5`, `atol=1e-6`, `NaN == NaN` alignment.
   - Index & row-order handling explicitly specified in `TaskSpec` (`ordered=True` vs `ordered=False` sorted canonicalization).
3. Abort immediately on the first failing test case and return the failure ratio + traceback snippet (used later by `v1.0` self-repair!).

### Stage 2: Reliable Hardware Micro-Benchmarker (`N = 100,000+`)
Only candidates passing 100% of Stage 1 advance to Stage 2:
1. **Fair Boundary Contract:** If `TaskSpec.io_contract == "pandas_df"`, inputs arrive as `pd.DataFrame` and outputs must be `pd.DataFrame`. Any internal `pl.from_pandas(df)` / `.to_pandas()` conversion stays *inside* the timed block so unrealistic conversion costs are penalized honestly.
2. **Pre-Generated Scale Inputs:** Generate large benchmark inputs once per worker batch rather than paying generation cost per rollout.
3. **Warmup + Median Timing:**
   - Run `1` warmup iteration (triggers NumPy/Polars thread-pool initialization and CPU cache warming).
   - Run `K = 5` timed iterations using `time.perf_counter_ns()`, taking the **median** (`np.median`) to suppress Windows OS scheduler spikes.
   - Measure **peak memory** delta via `tracemalloc` (Python allocations) and process working-set (`psutil`) snapshots where relevant.
4. **Correctness Check at Scale:** Verify final output from the `N=100,000` run also matches the cached reference output (catches overflow or large-scale chunking bugs that didn't trigger at `N=50`).

---

## 4. Internal Data Contracts

### `TaskSpec` Schema (JSONL)
```json
{
  "task_id": "row_loop_0042",
  "category": "01_row_loop",
  "entrypoint": "transform",
  "io_contract": "pandas_df",
  "ordered": true,
  "float_rtol": 1e-5,
  "float_atol": 1e-6,
  "input_schema": {
    "df": {
      "type": "dataframe",
      "columns": {
        "user_id": {"dtype": "int64", "min": 1, "max": 5000, "nullable": false},
        "amount": {"dtype": "float64", "min": -500.0, "max": 5000.0, "nullable": true},
        "tier": {"dtype": "category", "values": ["free", "pro", "ent"], "nullable": true}
      }
    }
  },
  "slow_code": "def transform(df: pd.DataFrame) -> pd.DataFrame:\n    ...",
  "baseline_median_ms": 184.2,
  "baseline_peak_mb": 42.5,
  "split": "train"
}
```

### `SandboxResult` Schema
```python
@dataclass(slots=True)
class SandboxResult:
    ast_valid: bool
    syntax_valid: bool
    passed_cases: int
    total_cases: int
    all_passed: bool
    baseline_ms: float | None
    candidate_ms: float | None
    speedup: float | None
    baseline_peak_mb: float | None
    candidate_peak_mb: float | None
    error_type: str | None      # "ASTViolation" | "Timeout" | "AssertionMismatch" | "RuntimeError"
    error_detail: str | None    # Truncated diagnostic message for logging / v1.0 repair
```
