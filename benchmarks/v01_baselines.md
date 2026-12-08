# Baseline Evaluation Report — `Qwen/Qwen2.5-Coder-1.5B-Instruct`

- **Device:** `cuda`
- **Tasks Evaluated:** `12`
- **Syntax Valid:** `12/12` (100.0%)
- **AST Valid:** `12/12` (100.0%)
- **Equivalence Pass@1:** `5/12` (41.7%)
- **Verified >= 2.0x Speedup:** `1/12`
- **Safe Geometric-Mean Speedup (all tasks, fallback=1.0x):** `1.43x`
- **Solved-Only Geometric-Mean Speedup:** `0.85x`
- **Mean Reward:** `-0.021`

## Per-Task Breakdown

| Task ID | Category | Status | Passed Cases | Base (ms) | Cand (ms) | Speedup | Reward | Failure Reason |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `row_loop_01_orders` | `01_row_loop` | **FAIL** | 0/13 | 1120.36 | - | - | -1.00 | TypeError: [empty_0] TypeError: DataFrame.__init__() got an unexpected keyword ar |
| `row_loop_02_alerts` | `01_row_loop` | **FAIL** | 4/13 | 183.18 | - | - | -0.85 | AssertionMismatch: [dense_nulls] column 'alert': value mismatch at valid pos 5 (expected  |
| `row_apply_01_shipping` | `02_row_apply` | **FAIL** | 0/13 | 344.85 | - | - | -1.00 | NameError: [empty_0] NameError: name 'pd' is not defined |
| `row_apply_02_risk_score` | `02_row_apply` | **PASS** | 13/13 | 1314.97 | 889.34 | 1.48x | 1.06 | - |
| `concat_loop_01_filter` | `03_concat_loop` | **PASS** | 13/13 | 395.17 | 497.76 | 0.79x | 0.20 | - |
| `concat_loop_02_loc_append` | `03_concat_loop` | **FAIL** | 0/13 | 422.14 | - | - | -1.00 | NameError: [empty_0] NameError: name 'pd' is not defined |
| `groupby_udf_01_zscore` | `04_groupby_udf` | **FAIL** | 3/13 | 364.53 | - | - | -0.88 | NameError: [dense_nulls] NameError: name 'valid' is not defined. Did you mean: 'v |
| `groupby_udf_02_account_agg` | `04_groupby_udf` | **PASS** | 13/13 | 703.75 | 14.07 | 50.03x | 4.66 | - |
| `rolling_state_01_drawdown` | `05_rolling_state` | **PASS** | 13/13 | 45.11 | 484.80 | 0.09x | 0.20 | - |
| `rolling_state_02_step_delta` | `05_rolling_state` | **PASS** | 13/13 | 60.34 | 745.24 | 0.08x | 0.20 | - |
| `string_parse_01_sku_prefix` | `06_string_parse` | **FAIL** | 1/13 | 48.86 | - | - | -0.96 | KeyError: [empty_0] KeyError: 0 |
| `string_parse_02_err_code` | `06_string_parse` | **FAIL** | 3/13 | 71.63 | - | - | -0.88 | NameError: [dense_nulls] NameError: name '_PAT' is not defined |
