# vecopt — Task Corpus, Edge-Case Fuzzer & Benchmark Spec

**Document Owner:** Corpus & Fuzzing Engineer Hat  
**Core Insight:** In RLVR, the quality and difficulty distribution of your task corpus determines whether the model learns real optimization techniques or memorizes boilerplate tricks.

---

## 1. Corpus Design Requirements

Every task in `vecopt` must satisfy **four strict validation filters** before entering `train`, `val`, or `held_out`:

1. **Self-Contained Entrypoint:** Takes typed arguments (`pd.DataFrame`, `np.ndarray`, or primitive scalars) and returns deterministic outputs cleanly.
2. **Meaningful Optimization Headroom:** Baseline `slow_code` must run reliably and take **$\ge 20\text{ ms}$** (ideally `30 ms – 1,500 ms`) at target benchmark scale (`N=50k..200k` rows), so speedup measurements sit well above OS timer noise.
3. **Rich Edge-Case Coverage:** Must survive `0`-row, `1`-row, nullable, and duplicate-key inputs without crashing in the reference implementation itself (or explicitly declare valid domain preconditions in `input_schema`).
4. **Leak-Free Template Separation:** `held_out` tasks must come from distinct domains, column schemas, and algorithmic patterns not duplicated in `train`.

---

## 2. Where Tasks Come From (Two Complementary Sources)

### Source A: Permissive Open-Source Mining + Extraction (`v0.1`–`v0.2`)
- Extract real inefficient Python/Pandas transforms from permissive OSS data pipelines, Kaggle-style ETL notebooks, and classic anti-pattern benchmarks.
- Normalize function signatures into clean `TaskSpec` schemas and filter automatically through the baseline runtime gate ($\ge 20\text{ ms}$).

### Source B: Controlled Programmatic & Teacher Synthesis (`v0.2`)
- Generate diverse synthetic slow functions across all **6 anti-pattern categories** (`01_row_loop`, `02_row_apply`, `03_concat_loop`, `04_groupby_udf`, `05_rolling_state`, `06_string_parse`), varying:
  - Domain semantics (e-commerce carts, IoT sensor windows, financial ledgers, clickstream logs, text cleanup).
  - Multi-step composition (e.g., filter $\rightarrow$ rolling window $\rightarrow$ conditional penalty $\rightarrow$ group aggregation).
  - Real traps (`NaN` propagation inside `np.where` vs `pd.Series`, division by zero returning `inf`/`NaN`, tie-breaking in rankings/sorts, `groupby(..., observed=True)`).
- Every synthesized task is validated deterministically: it only enters the corpus if the reference code runs cleanly on all generated fuzzed inputs and meets the runtime threshold.

---

## 3. Schema-Driven Edge-Case Fuzzer (`src/vecopt/fuzz/`)

Instead of checking 1 or 2 static unit tests, each `TaskSpec.input_schema` deterministically generates a **12-case adversarial battery**:

| Case Group | Generated Scenarios | Catches These Classic LLM Bugs |
| :--- | :--- | :--- |
| **Empty & Minimal** | `0` rows, `1` row | Shape collapses, `IndexError` on `.iloc[0]`, Polars empty schema dtype mismatches |
| **Null Saturation** | Random 20% `NaN`/`None` + all-null column | `np.where` silently turning `NaN` into false branch; `sum()`/`mean()` null skipping differences |
| **Key & Order Stress** | All-identical keys, unsorted keys, duplicate join keys | `groupby` ordering drift, silent Cartesian blowups, wrong first/last tie-breaking |
| **Numeric Boundaries** | Zeros, negatives, very large/small floats, integer overflow boundaries | `0/0` behavior (`NaN` vs exception), `int32` overflow in NumPy vs Python arbitrary ints |
| **String Edge Cases** | Empty strings `""`, regex metacharacters, leading/trailing spaces, non-ASCII | Regex escape bugs, `.str` null handling |
| **Randomized Scale** | Random seeds at `N=50` (Stage 1) and `N=100,000` (Stage 2) | General correctness & floating-point precision |

---

## 4. Dataset Splits & Scale Targets

| Split | Target Count | Source Policy | Role |
| :--- | :--- | :--- | :--- |
| **`seed_dev`** (`v0.1`) | `50` tasks + `25` injected-bug tests | Hand-authored & verified | Debug sandbox, AST guard, timing variance, zero-shot baselines |
| **`train`** (`v0.2+`) | `2,000 – 3,500` tasks | Mined + validated synthesized tasks | SFT warmup + GRPO rollouts |
| **`val`** (`v0.2+`) | `200` tasks | Disjoint templates & seeds | Checkpoint selection, KL & hyperparameter tuning |
| **`held_out`** (`v0.2+`) | `150+` tasks | **Strict unseen real-world + curated messy pipelines** | Final paper/portfolio evaluation table (never trained on!) |

---

## 5. Equivalence Normalization Rules

To avoid unfair penalization on harmless formatting differences while catching real bugs:
- **Dtype flexibility (where safe):** `int32`/`int64` or `ArrowDtype` vs NumPy `int64` can be configured as equivalent if exact integer values match, unless `strict_dtype=true` is set.
- **Row order:** Only ignored (`ordered=false`) for tasks explicitly marked order-invariant (e.g., unsorted group aggregations), in which case both DataFrames are deterministically sorted across all columns before comparison.
- **Pandas index preservation:** For `io_contract == "pandas_df"`, preserving index alignment (unless reset explicitly by the reference function) is enforced directly by comparison assertions.
