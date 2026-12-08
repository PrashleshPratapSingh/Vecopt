# vecopt — Solo-Engineer Multi-Role Operating Playbook

Running an RLVR project solo fails most often when engineers jump straight into GPU training before their verifier and dataset are airtight. Work through one engineering hat at a time using explicit Exit Gates.

---

## Role Map

| Role Hat | Core Responsibility | Primary Artifacts | Main Trap to Avoid |
| :--- | :--- | :--- | :--- |
| **1. Product & Spec Lead** | Enforce narrow single-function scope, fair benchmark contracts, and version gates | `01-prd.md`, `06-version-roadmap.md` | Expanding scope into multi-file repo agents or bloated web UIs |
| **2. Sandbox & Security Engineer** | Isolate candidate execution, enforce AST allowlists, prevent in-place mutation cheats, stabilize timings | `src/vecopt/sandbox/`, `tests/test_sandbox.py` | Letting candidate code mutate input `df` or read global test state |
| **3. Corpus & Fuzzing Engineer** | Curate slow functions, write schema-driven edge-case fuzzers, maintain leak-free held-out eval set | `corpus/`, `src/vecopt/fuzz/`, `eval/held_out/` | Training and evaluating on identical templates or weak happy-path tests |
| **4. ML / GRPO Post-Training Engineer** | Run SFT warmup, tune GRPO hyperparameters ($G$, $\beta_{\text{KL}}$, reward clipping), monitor collapse | `training/`, `notebooks/`, reward/KL logs | Training RL without checking $\text{std}(r)=0$ collapse or KL explosion |
| **5. Benchmark & Eval Engineer** | Compute Pass@1/Pass@K, geometric-mean speedup, peak RSS, and compare against frontier APIs | `eval/`, `benchmarks/results.md` | Reporting cherry-picked max speedups instead of geometric mean across all tasks |

---

## How to Use AI Assistants Without Losing Ownership

Because `vecopt` is a flagship internship proof-of-work, **you must be able to explain every design decision, reward term, and failure mode in an interview.**

### Delegate to AI (Fast Scaffolding)
- Subprocess CLI glue (`typer`/`argparse`), JSONL serialization, plotting scripts (`matplotlib`)
- Boilerplate Pytest test generation for schema parsers
- Initial slow-function draft templates (before filtering through your validator)

### Own 100% Yourself (Core Engineering)
- **AST sandbox & equivalence assertions:** Exactly what mutations, dtypes, float tolerances, and edge cases define "mathematically equivalent."
- **Reward function math:** Why correctness dominates speed, how speedup is bounded ($\log_2$), and how `0`-variance groups behave.
- **GRPO training dynamics:** Reading loss, KL divergence, completion length drift, and reward curves to diagnose reward hacking or policy collapse.
- **Error analysis:** Inspecting failed edge cases and slow-winning rollouts after every training milestone.

---

## Mandatory Exit Gates Between Versions

1. **Sandbox Gate (`v0.1`):** 100% detection rate on a hand-crafted adversarial test suite of deliberately broken rewrites (`NaN` bugs, off-by-one shifts, mutated inputs, banned `os`/`sys` imports, infinite loops).
2. **Data Gate (`v0.2`):** Held-out benchmark set verified disjoint from train/val tasks; every training task executes cleanly in baseline within `20 ms – 3000 ms`.
3. **Training Gate (`v0.3`):** Logged progression across Base $\rightarrow$ SFT $\rightarrow$ GRPO showing stable KL, rising Pass@1, rising speedup, and manually audited top rollouts free of cheats.
