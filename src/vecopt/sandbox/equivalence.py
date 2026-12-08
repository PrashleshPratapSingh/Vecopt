"""Contract-aware semantic equivalence checks across Pandas, NumPy, and scalar outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class EquivalenceResult:
    """Comparison outcome with human-readable mismatch details."""

    equivalent: bool
    reason: str | None = None


def _dtype_family(dtype: Any) -> str:
    """Map concrete NumPy/Pandas dtypes into broad semantic families."""
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_string_dtype(dtype) or dtype == object or isinstance(
        dtype, pd.CategoricalDtype
    ):
        return "string_or_obj"
    return str(dtype)


def _compare_series(
    expected: pd.Series,
    actual: pd.Series,
    *,
    rtol: float,
    atol: float,
    strict_dtype: bool,
    label: str,
) -> EquivalenceResult:
    """Compare two equal-length Pandas Series with NaN alignment and numeric tolerances."""
    if len(expected) != len(actual):
        return EquivalenceResult(False, f"{label}: length {len(actual)} != expected {len(expected)}")

    if len(expected) == 0:
        if strict_dtype and expected.dtype != actual.dtype:
            return EquivalenceResult(
                False, f"{label}: empty dtype {actual.dtype} != {expected.dtype}"
            )
        return EquivalenceResult(True)

    if strict_dtype and expected.dtype != actual.dtype:
        return EquivalenceResult(False, f"{label}: dtype {actual.dtype} != {expected.dtype}")

    exp_fam = _dtype_family(expected.dtype)
    act_fam = _dtype_family(actual.dtype)
    if exp_fam != act_fam and not ({exp_fam, act_fam} <= {"int", "float"}):
        return EquivalenceResult(
            False, f"{label}: incompatible dtype family {actual.dtype} vs {expected.dtype}"
        )

    if exp_fam in {"int", "float"} or act_fam in {"int", "float"}:
        exp_arr = pd.to_numeric(expected, errors="coerce").to_numpy(dtype=np.float64)
        act_arr = pd.to_numeric(actual, errors="coerce").to_numpy(dtype=np.float64)
        if not np.allclose(exp_arr, act_arr, rtol=rtol, atol=atol, equal_nan=True):
            mismatch = ~np.isclose(exp_arr, act_arr, rtol=rtol, atol=atol, equal_nan=True)
            idx = int(np.flatnonzero(mismatch)[0])
            return EquivalenceResult(
                False,
                f"{label}: numeric mismatch at pos {idx} (expected {exp_arr[idx]}, got {act_arr[idx]})",
            )
        return EquivalenceResult(True)

    exp_na = expected.isna().to_numpy()
    act_na = actual.isna().to_numpy()
    if not np.array_equal(exp_na, act_na):
        idx = int(np.flatnonzero(exp_na != act_na)[0])
        return EquivalenceResult(
            False,
            f"{label}: null mask mismatch at pos {idx} (expected na={exp_na[idx]}, got na={act_na[idx]})",
        )

    valid = ~exp_na
    if np.any(valid):
        exp_vals = expected.iloc[valid].astype(str if exp_fam == "string_or_obj" else expected.dtype)
        act_vals = actual.iloc[valid].astype(str if act_fam == "string_or_obj" else actual.dtype)
        ne_mask = exp_vals.to_numpy() != act_vals.to_numpy()
        if np.any(ne_mask):
            idx = int(np.flatnonzero(ne_mask)[0])
            return EquivalenceResult(
                False,
                f"{label}: value mismatch at valid pos {idx} "
                f"(expected {exp_vals.iloc[idx]!r}, got {act_vals.iloc[idx]!r})",
            )

    return EquivalenceResult(True)


def _canonical_sort_df(df: pd.DataFrame) -> pd.DataFrame:
    """Sort DataFrame deterministically by stringified column representations when order-invariant."""
    if df.empty:
        return df.reset_index(drop=True)
    sort_keys = pd.DataFrame({col: df[col].astype(str) for col in df.columns}, index=df.index)
    order = sort_keys.sort_values(by=list(df.columns), kind="mergesort").index
    return df.loc[order].reset_index(drop=True)


def _compare_dataframes(
    expected: pd.DataFrame,
    actual: Any,
    *,
    ordered: bool,
    check_index: bool,
    strict_dtype: bool,
    rtol: float,
    atol: float,
) -> EquivalenceResult:
    if not isinstance(actual, pd.DataFrame):
        return EquivalenceResult(
            False, f"Expected pandas.DataFrame, got {type(actual).__name__}"
        )

    if list(expected.columns) != list(actual.columns):
        return EquivalenceResult(
            False,
            f"Column mismatch: expected {list(expected.columns)}, got {list(actual.columns)}",
        )

    if expected.shape != actual.shape:
        return EquivalenceResult(
            False, f"Shape mismatch: expected {expected.shape}, got {actual.shape}"
        )

    if ordered:
        if check_index and not expected.index.equals(actual.index):
            return EquivalenceResult(False, "DataFrame index mismatch under ordered contract")
        exp_df = expected.reset_index(drop=True)
        act_df = actual.reset_index(drop=True)
    else:
        exp_df = _canonical_sort_df(expected)
        act_df = _canonical_sort_df(actual)

    for col in exp_df.columns:
        res = _compare_series(
            exp_df[col],
            act_df[col],
            rtol=rtol,
            atol=atol,
            strict_dtype=strict_dtype,
            label=f"column '{col}'",
        )
        if not res.equivalent:
            return res

    return EquivalenceResult(True)


def check_outputs_equivalent(
    expected: Any,
    actual: Any,
    *,
    io_contract: str = "pandas_df",
    ordered: bool = True,
    check_index: bool = True,
    strict_dtype: bool = False,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> EquivalenceResult:
    """Verify semantic equivalence according to the task's output contract."""
    if io_contract == "pandas_df":
        return _compare_dataframes(
            expected,
            actual,
            ordered=ordered,
            check_index=check_index,
            strict_dtype=strict_dtype,
            rtol=rtol,
            atol=atol,
        )

    if io_contract == "pandas_series":
        if not isinstance(actual, pd.Series):
            return EquivalenceResult(False, f"Expected pandas.Series, got {type(actual).__name__}")
        if ordered and check_index and not expected.index.equals(actual.index):
            return EquivalenceResult(False, "Series index mismatch under ordered contract")
        exp_s = expected if ordered else expected.sort_values(kind="mergesort").reset_index(drop=True)
        act_s = actual if ordered else actual.sort_values(kind="mergesort").reset_index(drop=True)
        return _compare_series(
            exp_s.reset_index(drop=True),
            act_s.reset_index(drop=True),
            rtol=rtol,
            atol=atol,
            strict_dtype=strict_dtype,
            label="series",
        )

    if io_contract == "numpy_array":
        if not isinstance(actual, np.ndarray):
            return EquivalenceResult(False, f"Expected numpy.ndarray, got {type(actual).__name__}")
        exp_arr = np.asarray(expected)
        if exp_arr.shape != actual.shape:
            return EquivalenceResult(
                False, f"Array shape mismatch: expected {exp_arr.shape}, got {actual.shape}"
            )
        if strict_dtype and exp_arr.dtype != actual.dtype:
            return EquivalenceResult(
                False, f"Array dtype mismatch: expected {exp_arr.dtype}, got {actual.dtype}"
            )
        if np.issubdtype(exp_arr.dtype, np.number) or np.issubdtype(actual.dtype, np.number):
            ok = np.allclose(exp_arr, actual, rtol=rtol, atol=atol, equal_nan=True)
            return EquivalenceResult(bool(ok), None if ok else "Numeric array mismatch")
        ok = np.array_equal(exp_arr, actual)
        return EquivalenceResult(bool(ok), None if ok else "Array value mismatch")

    if io_contract == "scalar":
        if isinstance(expected, (int, float, np.number)) and isinstance(
            actual, (int, float, np.number)
        ):
            ok = bool(np.isclose(float(expected), float(actual), rtol=rtol, atol=atol, equal_nan=True))
            return EquivalenceResult(ok, None if ok else f"Expected {expected}, got {actual}")
        ok = expected == actual
        return EquivalenceResult(bool(ok), None if ok else f"Expected {expected!r}, got {actual!r}")

    return EquivalenceResult(False, f"Unsupported io_contract: {io_contract}")
