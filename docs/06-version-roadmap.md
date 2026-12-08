# vecopt — Versioned Execution Roadmap (`v0.1` $\rightarrow$ `v1.0`)

**Document Owner:** Product Lead & Release Engineer Hats  
**Golden Rule:** Do not write a single line of RL training code until `v0.1`'s sandbox, fuzzer, and adversarial bug tests pass 100%.

---

## Proposed Repository Layout

```text
vecopt/
├── docs/                       # Product, architecture, dataset, GRPO, roadmap docs
├── corpus/
│   ├── seed_dev/               # v0.1 hand-verified tasks + injected-bug adversarial suite
│   ├── train/                  # v0.2 mined + validated synthetic corpus
│   └── held_out/               # Strict unseen evaluation benchmark
├── src/vecopt/
│   ├── sandbox/                # ast_guard.py, worker.py, benchmarker.py
│   ├── fuzz/                   # schema-driven edge-case & scale DataFrame generator
│   ├── rewards/                # tiered bounded log-speedup reward function
│   ├── eval/                   # Pass@1, geometric-mean speedup, markdown report builder
│   └── cli.py                  # `vecopt optimize`, `vecopt eval`, `vecopt check-sandbox`
├── training/                   # SFT warmup scripts, GRPO trainer config, Colab helpers
├── notebooks/                  # Google Colab training & ablation notebooks
├── benchmarks/                 # Saved CSV/Markdown benchmark tables & training plots
└── tests/                      # Unit tests + adversarial reward-hacking test suite
```

---

## Version `v0.1` — Deterministic Sandbox, Fuzzer & Zero-Shot Baselines
**Goal:** Build the ground-truth ruler first—prove the AST guard, edge-case fuzzer, and micro-benchmarker catch bugs reliably and produce stable baseline timings.

- **Deliverables:**
  - [ ] `src/vecopt/sandbox/`: `ast_guard.py` + isolated subprocess worker (`worker.py`) + two-stage execution & median micro-benchmarker (`benchmarker.py`).
  - [ ] `src/vecopt/fuzz/`: Schema-driven generator producing 12 adversarial cases (`N=0`, `1`, nulls, duplicates, boundary values) + `N=100k` scale inputs.
  - [ ] `corpus/seed_dev/`: `50` diverse slow Python/Pandas functions across all 6 categories + `25` deliberately broken adversarial candidate rewrites (subtle `NaN`, index, mutation, and import-escape traps).
  - [ ] `src/vecopt/eval/`: Baseline runner evaluating zero-shot `Qwen2.5-Coder-1.5B` (and optional `3B`) locally on your RTX GPU.
- **Exit Gate:**
  - `100%` of the `25` deliberately broken adversarial rewrites are caught and penalized appropriately.
  - Timing variance across repeated identical runs stays low (relative median deviation $< 5\%$ on stable tasks).
  - Baseline zero-shot Pass@1 and geometric-mean speedup logged to `benchmarks/v01_baselines.md`.

---

## Version `v0.2` — Validated Task Corpus (`2,000+`) & SFT Warmup
**Goal:** Scale the validated training/held-out datasets and run a clean SFT warmup so the base model emits clean, schema-compliant rewrites before RL starts.

- **Deliverables:**
  - [ ] Corpus extraction & programmatic synthesis pipeline producing `2,000+` validated `train` tasks, `200` `val` tasks, and `150+` strict unseen `held_out` tasks.
  - [ ] Leak audit confirming disjoint task domains/schemas between `train` and `held_out`.
  - [ ] Fast SFT dataset builder keeping only verified `(slow_code -> fast_code)` pairs passing Stage 1 + Stage 2 with speedup $\ge 1.5\times$.
  - [ ] `notebooks/01_sft_warmup.ipynb`: LoRA SFT training on Colab / RTX GPU (`1–2` epochs).
- **Exit Gate:**
  - Zero `held_out` leakage; 100% of `train`/`val`/`held_out` baselines execute cleanly in the sandbox.
  - SFT checkpoint clearly improves syntax validity and `held_out` Pass@1 over zero-shot base.

---

## Version `v0.3` — GRPO Post-Training & Anti-Hack Audit
**Goal:** Train the model with execution-verified GRPO rewards so it optimizes beyond static SFT imitations, and prove the gains are real.

- **Deliverables:**
  - [ ] `src/vecopt/rewards/`: Bounded log-speedup + peak-memory reward module with clean unit tests.
  - [ ] `training/grpo_train.py` & `notebooks/02_grpo_train.ipynb`: LoRA GRPO loop with parallel CPU sandbox reward workers, KL tracking, and zero-variance group diagnostics.
  - [ ] Reward, KL divergence, completion length, and held-out validation curves logged throughout training.
  - [ ] Manual rollout audit report checking the top 25 highest-speedup GRPO outputs for any unforeseen reward shortcuts.
- **Exit Gate:**
  - Zero reward-hacking exploits found in audited rollouts.
  - GRPO checkpoint achieves higher `held_out` Pass@1 equivalence AND higher geometric-mean speedup than both zero-shot base and SFT checkpoints.

---

## Version `v1.0` — Multi-Turn Error Repair, `vecopt` CLI & Final Ablations
**Goal:** Add inference-time self-correction, package a practical developer CLI, and publish complete, reproducible engineering benchmarks.

- **Deliverables:**
  - [ ] 1-step inference error-repair loop: if attempt 1 fails Stage 1 (`AssertionMismatch` / `RuntimeError`), pass the exact failing edge case/traceback back once for repair (`Pass@1` vs `Repair@2` ablation!).
  - [ ] `vecopt optimize <file.py>`: Scans a Python file for slow DataFrame transforms, runs local GRPO model + full fuzzer/benchmarker, and outputs verified diffs with proof (`passed 12/12 edge cases, 4.2x faster`).
  - [ ] Final benchmark report comparing: `Base` vs. `SFT` vs. `GRPO` vs. `GRPO + 1-Step Repair` vs. large prompted API models across all 6 task categories.
- **Exit Gate:**
  - Fresh-clone setup + `pytest` + `vecopt eval` reproduce reported held-out metrics cleanly.
