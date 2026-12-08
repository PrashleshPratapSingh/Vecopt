# vecopt — GRPO Post-Training, Reward Design & Evaluation Plan

**Document Owner:** ML Post-Training & Benchmark Eval Engineer Hats  
**Base Policy Model:** `Qwen2.5-Coder-1.5B-Instruct` (fast iteration) $\rightarrow$ `Qwen2.5-Coder-3B-Instruct` (`v0.3` / `v1.0`)  
**Training Stack:** PyTorch + Hugging Face `trl` (`GRPOTrainer`) / clean PyTorch loop + LoRA (`peft`)

---

## 1. Two-Stage Training Strategy: SFT Warmup $\rightarrow$ GRPO

### Why Not Jump Straight to Pure RL on Every Model?
If a small model fails to output valid code blocks or consistently trips over Polars/NumPy APIs, all $G$ samples in a group score `-1.0` ($\text{std}(r) = 0 \Rightarrow A_i = 0 \Rightarrow \text{zero gradient}$).

1. **Stage A — Lightweight SFT Warmup (`v0.2`):**
   - Train LoRA on ~500–1,000 verified `(slow_code, verified_fast_code)` pairs strictly to align output structure (clean code block, preserving entrypoint signature, `NaN`-safe idioms).
   - Keep SFT short (1–2 epochs) so the model retains exploration diversity for RL!
2. **Stage B — GRPO Post-Training (`v0.3`):**
   - Sample $G = 4 \text{ to } 8$ completions per slow task.
   - Run all candidates in the CPU execution sandbox pool (`docs/03-architecture.md`) to obtain deterministic rewards $\{r_1, \dots, r_G\}$.
   - Compute group-normalized advantages:
     $$A_i = \frac{r_i - \text{mean}(r_1 \dots r_G)}{\text{std}(r_1 \dots r_G) + 10^{-6}}$$
   - Update LoRA weights with clipped policy gradient + KL penalty ($\beta \approx 0.02\text{–}0.05$) against the frozen reference policy.
   - **VRAM Trick (LoRA Adapter Toggle):** Because only LoRA adapters are trained, the frozen reference model $\pi_{\text{ref}}$ shares the **exact same base weights** in VRAM (disable LoRA during the `ref` logprob forward pass—saving gigabytes of VRAM).

---

## 2. Tiered Bounded Reward Function

Design the reward hierarchy so **no fast-but-broken hack can outscore slow working code**:

| Outcome | Condition | Scalar Reward |
| :--- | :--- | :--- |
| **AST / Syntax / Timeout** | Fails AST allowlist, syntax error, or exceeds timeout | `-2.0` |
| **Partial Edge-Case Failure** | Runs safely, passes $p \in [0, 1)$ fraction of fuzzed cases | `-1.0 + 0.5 * p` |
| **Correct but Slower** | Passes 100% of edge + scale cases, `speedup < 1.0` | `+0.2` |
| **Correct & Faster** | Passes 100% of cases, `speedup >= 1.0` | `0.5 + min(log2(speedup), 4.0) + mem_bonus` |

- `mem_bonus`: small bounded tie-breaker (`+0.0` to `+0.3` when candidate peak RSS drops significantly relative to baseline).
- **Why $\log_2(\text{speedup})$ capped at `4.0` ($16\times$)?** Without a log cap, one outlier task with a `400x` loop speedup creates massive gradient spikes that destabilize training across normal tasks.
- **Degenerate Batch Handling:** Track the fraction of groups per step where $\text{std}(r) = 0$. If too many groups have zero variance, adjust problem difficulty mix or sampling temperature (`T = 0.8..1.0`).

---

## 3. Hardware Split: Windows RTX GPU vs. Google Colab

| Environment | Best Used For | Practical Notes |
| :--- | :--- | :--- |
| **Local Windows + NVIDIA RTX GPU** | Sandbox & fuzzer verification, 20-step GRPO sanity runs, held-out benchmark evaluation, local `vecopt` CLI inference | CPU sandbox workers parallelize across your desktop cores cleanly; keep LoRA + 4-bit/bf16 weights matched to your exact VRAM |
| **Google Colab (T4 16 GB / L4 24 GB)** | Full multi-hour SFT and GRPO training runs | Pack dataset JSONL locally, copy to `/content/` (not Drive I/O), and save LoRA checkpoints every ~50 steps to `/content/drive/MyDrive/vecopt/runs/` with `--resume` |

---

## 4. Anti-Reward-Hacking Checklist (`v0.3`)

During RL training, manually inspect the top 20 highest-reward completions every few hundred steps for classic RL shortcuts:
1. Returning cached constants or memorizing sample values (defeated by randomized fuzzer seeds per rollout batch!).
2. Lowering float precision or dropping `NaN` rows (defeated by strict schema & `NaN == NaN` assertions).
3. Using `eval` / `ctypes` / global monkey-patching (defeated by `ast_guard.py` + separate-process execution).
4. Cheating timers by returning lazy Polars `LazyFrame` objects instead of materialized `pd.DataFrame` (defeated by strict `isinstance(out, pd.DataFrame)` / shape validation *inside* the timed contract).

---

## 5. Evaluation Matrix (`eval/`)

Evaluate **every checkpoint** (`Base 1.5B/3B`, `SFT`, `GRPO`, and prompted frontier baselines) on the untouched `held_out` set (`150+` tasks):

1. **Equivalence Pass@1 & Pass@4:** Exact % of held-out tasks passing 100% of fuzzed edge cases and scale checks.
2. **Geometric-Mean Speedup (Safe Corrected Score):** Compute geometric mean across *all* held-out tasks (assigning failing/slower attempts `1.0x` under fallback-safe routing, and separately reporting raw speedup on solved tasks).
3. **Win Rate ($\ge 2\times$ Faster & Verified):** % of tasks achieving verified $\ge 2\times$ runtime reduction.
4. **Peak Memory Delta:** Median % peak memory reduction across solved tasks.
5. **Category Breakdown:** Per-category scores across `01_row_loop` through `06_string_parse` to pinpoint where RL improved vs. regressed.
