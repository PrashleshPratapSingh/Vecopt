# vecopt — Product & Engineering Requirements Document (PRD)

**Document Owner:** Product & ML Lead Hat  
**Status:** Active Spec (`v0.1` Baseline Ready)  
**Target Environment:** Local Windows + NVIDIA RTX GPU (sandbox, debugging, eval, inference) + Google Colab (extended LoRA/SFT/GRPO runs)

---

## 1. Problem Statement

Real-world Python data pipelines are routinely slowed down by anti-patterns—`.iterrows()`, row-wise `.apply(axis=1)`, Python `for`-loops mutating DataFrames, chained `.loc` updates, repeated `pd.concat` inside loops, and unindexed joins.

General-purpose LLMs attempt to rewrite these snippets, but consistently fail in two ways:
1. **Silent Semantic Bugs:** They break on `NaN` propagation, empty inputs, duplicate join keys, division by zero, or index/dtype shifts while passing happy-path checks.
2. **Unverified "Looks Fast" Code:** They guess rewrites that crash, raise runtime errors, or run *slower* once DataFrame conversion overhead is measured.

`vecopt` trains a specialized `1.5B–3B` local model using **Reinforcement Learning with Verifiable Rewards (GRPO)** so that correctness and hardware speedup directly shape model weights.

---

## 2. Target Users & Concrete Outputs

1. **ML / Data Engineers & CI Pipelines (CLI Output):** Run `vecopt optimize target.py` locally to get verified NumPy/Polars rewrites paired with objective proof (`120/120 edge-case tests passed, 4.7x median speedup, -62% peak RSS`).
2. **ML Engineering Evaluation & Research Artifact:** A completely reproducible RLVR codebase with clean ablations showing how SFT warmup + GRPO + deterministic fuzzing lifts a tiny open model past large prompted baselines.

---

## 3. Core Engineering Invariants

- **Correctness Strictly Dominates Speed:** Broken code that runs in `0.1 ms` must *always* score worse than slow working code. Speedup reward only unlocks after 100% of equivalence tests pass.
- **No LLM-as-Judge in Training or Eval:** Every reward signal and benchmark score comes strictly from subprocess execution, property-based DataFrame assertions, and measured CPU runtime/memory.
- **Honest Conversion Accounting:** If the input contract takes a `pd.DataFrame` and returns a `pd.DataFrame`, conversion time (`pl.from_pandas` / `.to_pandas()`) is included inside the benchmark timer.
- **Zero Untrusted In-Process Execution:** Candidate rewrites always run in isolated worker subprocesses with strict AST import restrictions, memory/time caps, and deep-copied inputs.

---

## 4. Explicit Non-Goals (Scope Guardrails)

To keep the engineering razor-sharp and avoid bloated scope creep:
- No web SaaS portal, React/FastAPI dashboard, user accounts, or Postgres telemetry server.
- No distributed Spark/Dask cluster scheduling or C++/CUDA kernel compilation in `v0.1`–`v1.0` (keep execution strictly single-node Python / NumPy / Pandas / Polars so verification takes milliseconds).
- No multi-file whole-repository refactoring—target self-contained, single-function or module-level data transforms with explicit typed schemas.

---

## 5. Optimization Anti-Pattern Taxonomy

| Category ID | Pattern | Slow Example | Vectorized Target |
| :--- | :--- | :--- | :--- |
| `01_row_loop` | Row iteration | `df.iterrows()`, `df.itertuples()` accumulating state | NumPy ufuncs, boolean masks, Polars expressions |
| `02_row_apply` | Row-wise Python UDF | `df.apply(fn, axis=1)` conditionals/math | `np.select` / `np.where` / `pl.when().then()` |
| `03_concat_loop` | Quadratic accumulation | `pd.concat` or `.loc[i]` append in `for` loop | Preallocated arrays, list-build, vectorized expand |
| `04_groupby_udf` | Custom group loops | `df.groupby(...).apply(python_loop)` | Built-in Polars/Pandas grouped expressions & windows |
| `05_rolling_state` | Manual sliding/lag loops | Manual index loops for lags, EMA, streaks, diffs | `.shift()`, `.diff()`, `.rolling_*()`, `cummax()` |
| `06_string_parse` | Loop string/regex extraction | Python `[re.search(...) for s in df['col']]` | Vectorized `.str` / Polars `str.extract` |

---

## 6. Versioned Acceptance Criteria

### `v0.1` — Verifier, Fuzzer & Baselines
- Subprocess execution sandbox + AST import/builtin sanitizer + 2-stage test runner (fast `N=50` edge cases $\rightarrow$ full `N=100,000` median timer).
- Minimum `50` diverse seed tasks across all 6 categories, plus negative adversarial suite of subtle semantic bugs (ensuring verifier catches 100% of injected `NaN`/index/empty-frame bugs).
- Baseline benchmark table measuring zero-shot base `Qwen2.5-Coder` (`1.5B`/`3B`).

### `v0.2` — Validated Corpus & SFT Warmup
- `2,000+` validated training tasks + `200` validation tasks + `150+` strict held-out benchmark tasks (disjoint templates/functions).
- SFT warmup pipeline producing measurable jump in valid syntax + Pass@1 equivalence over zero-shot base.

### `v0.3` — GRPO Training & Anti-Hack Audit
- Full GRPO training loop (LoRA policy + adapter-toggled frozen reference + CPU sandbox reward pool).
- Manual audit of top high-reward rollouts confirming zero reward hacking.
- Held-out Pass@1 equivalence and geometric-mean speedup decisively beat both base and SFT checkpoints.

### `v1.0` — Multi-Turn Repair, CLI & Public Benchmark Release
- Inference-time 1-step error-feedback loop (feeding tracebacks/edge-case diff back to model once if first sample fails).
- Clean `vecopt` CLI (`optimize`, `bench`, `eval`) generating side-by-side verified diffs + speed/memory tables.
- Complete reproducible ablation report and setup scripts verified end-to-end.
