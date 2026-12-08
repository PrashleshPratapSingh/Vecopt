# vecopt

**Verifiable RL (GRPO) post-training engine that teaches compact open coder models to rewrite slow Python/Pandas pipelines into verified, vectorized NumPy and Polars code.**

---

## First-Principles Core

Instead of relying on prompting or LLM-as-judge heuristics, `vecopt` optimizes code generation directly against deterministic execution reality:

1. **Semantic Equivalence First:** Every candidate rewrite executes in an isolated subprocess against randomized property-based edge cases (`0` rows, `1` row, `NaN`/`None` nulls, duplicate keys, dtype edge cases, float tolerances).
2. **Fair Hardware Timing:** Only candidates passing 100% of correctness tests are timed at scale (`N=100,000+` rows, median across warmed runs, including Pandas $\leftrightarrow$ Polars conversion overhead when callers expect a `pd.DataFrame`).
3. **GRPO Without a Critic Model:** Using Group Relative Policy Optimization, a compact `1.5B–3B` open coder model samples $G$ candidate rewrites per slow function, scores them deterministically, normalizes rewards within the group, and shifts probability toward rewrites that are both **bug-free** and **measurably faster**.

---

## Versioned Build Plan

| Version | Milestone | Core Goal | Key Exit Metric |
| :--- | :--- | :--- | :--- |
| **v0.1** | Deterministic Sandbox, Fuzzer & Baselines | Build isolated execution verifier, AST safety guard, benchmarker, and measure zero-shot baselines | Zero false-pass on injected semantic-bug test suite; baseline table logged |
| **v0.2** | Validated Corpus & SFT Warmup | Curate `2,000+` validated slow-to-fast tasks + held-out benchmark; run SFT format/syntax warmup | Pass@1 equivalence improves cleanly over zero-shot base on held-out eval |
| **v0.3** | GRPO Post-Training & Anti-Hack Audit | Train `1.5B–3B` policy with execution-verified GRPO rewards; audit & plug reward shortcuts | Beats SFT and prompted baselines on `Correctness × Geometric-Mean Speedup` |
| **v1.0** | Multi-Turn Self-Repair CLI & Ablations | Add 1-step error-feedback inference loop, `vecopt` CLI diff runner, and full ablation report | Reproducible end-to-end benchmark report comparing base, SFT, GRPO, and frontier APIs |

---

## Documentation Index

1. [Product Requirements Document (PRD)](docs/01-prd.md) — Scope, task taxonomy, non-goals, invariants, and version acceptance criteria.
2. [Solo-Engineer Multi-Role Playbook](docs/02-roles-and-ownership.md) — Responsibilities, exit gates, and AI delegation boundaries across engineering hats.
3. [Technical Architecture](docs/03-architecture.md) — Sandbox isolation, two-stage fast-fail verifier, micro-benchmarking protocol, and training loop layout.
4. [Task Corpus & Verifier Spec](docs/04-dataset-and-verifier.md) — Anti-pattern taxonomy, dataset construction, property-based edge-case fuzzing, and held-out benchmark rules.
5. [GRPO Training, Rewards & Evaluation](docs/05-grpo-training-and-eval.md) — GRPO math, bounded reward shaping, Colab + local RTX GPU workflow, and eval metrics.
6. [Version Roadmap & Execution Backlog](docs/06-version-roadmap.md) — Step-by-step deliverables and go/no-go gates for `v0.1` through `v1.0`.
