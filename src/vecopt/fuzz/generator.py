"""Deterministic schema-driven edge-case and scale DataFrame/array fuzzing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_EDGE_STRINGS: tuple[str, ...] = (
    "",
    "   ",
    "normal-item",
    "SKU-42-pro",
    "err=404 timeout",
    "err=0 ok",
    "[tag](x)*?",
    "prefix_only",
    "a-b-c-d",
    "utf8_café_12",
)


def _apply_null_mask(
    values: np.ndarray | list[Any],
    rng: np.random.Generator,
    null_prob: float,
    *,
    is_numeric: bool = False,
) -> Any:
    """Inject missing values deterministically according to null_prob."""
    n = len(values)
    if n == 0 or null_prob <= 0.0:
        return values
    mask = rng.random(n) < null_prob
    if null_prob >= 1.0:
        mask[:] = True

    if is_numeric:
        arr = np.asarray(values, dtype=np.float64).copy()
        arr[mask] = np.nan
        return arr

    out = list(values)
    for idx, is_null in enumerate(mask):
        if is_null:
            out[idx] = None
    return out


def _generate_column(
    col_spec: dict[str, Any],
    n_rows: int,
    rng: np.random.Generator,
    mode: str,
) -> pd.Series:
    """Generate a single Pandas Series matching column schema and edge-case mode."""
    dtype = col_spec["dtype"]
    nullable = bool(col_spec.get("nullable", False))
    null_prob = 0.0
    if nullable:
        if mode == "all_nulls":
            null_prob = 1.0
        elif mode == "dense_nulls":
            null_prob = 0.35
        elif mode != "no_nulls":
            null_prob = 0.12

    if n_rows == 0:
        if dtype == "int64":
            return pd.Series([], dtype="float64" if nullable else "int64")
        if dtype == "float64":
            return pd.Series([], dtype="float64")
        if dtype == "bool":
            return pd.Series([], dtype="bool")
        return pd.Series([], dtype="object")

    if dtype == "int64":
        lo = int(col_spec.get("min", 0))
        hi = int(col_spec.get("max", 1000))
        if mode == "constant_vals":
            arr = np.full(n_rows, lo, dtype=np.int64)
        elif mode == "duplicate_keys":
            pool_hi = min(hi, lo + 3)
            arr = rng.integers(lo, pool_hi + 1, size=n_rows, dtype=np.int64)
        elif mode == "zeros_and_negatives":
            choices = np.array([v for v in (lo, -1, 0, 1, hi) if lo <= v <= hi] or [lo], dtype=np.int64)
            arr = rng.choice(choices, size=n_rows)
        elif mode == "extreme_bounds":
            arr = rng.choice(np.array([lo, hi], dtype=np.int64), size=n_rows)
        elif mode == "unsorted_reverse":
            arr = np.linspace(hi, lo, num=n_rows, dtype=np.int64)
        else:
            arr = rng.integers(lo, hi + 1, size=n_rows, dtype=np.int64)
        if null_prob > 0.0:
            arr = _apply_null_mask(arr, rng, null_prob, is_numeric=True)
        return pd.Series(arr)

    if dtype == "float64":
        lo = float(col_spec.get("min", -100.0))
        hi = float(col_spec.get("max", 1000.0))
        if mode == "constant_vals":
            arr = np.full(n_rows, (lo + hi) * 0.5, dtype=np.float64)
        elif mode == "zeros_and_negatives":
            base = [v for v in (lo, -1e-6, -0.0, 0.0, 1e-6, hi) if lo <= v <= hi]
            arr = rng.choice(np.array(base or [0.0], dtype=np.float64), size=n_rows)
        elif mode == "extreme_bounds":
            arr = rng.choice(np.array([lo, hi, lo + 1e-9, hi - 1e-9], dtype=np.float64), size=n_rows)
        elif mode == "unsorted_reverse":
            arr = np.linspace(hi, lo, num=n_rows, dtype=np.float64)
        else:
            arr = rng.uniform(lo, hi, size=n_rows)
        if null_prob > 0.0:
            arr = _apply_null_mask(arr, rng, null_prob, is_numeric=True)
        return pd.Series(arr, dtype="float64")

    if dtype == "bool":
        if mode == "constant_vals":
            arr = np.ones(n_rows, dtype=bool)
        else:
            arr = rng.integers(0, 2, size=n_rows, dtype=bool)
        return pd.Series(arr, dtype="bool")

    if dtype in {"string", "category"}:
        values = list(col_spec.get("values") or _EDGE_STRINGS)
        if mode == "string_edge" and not col_spec.get("values"):
            pool = list(_EDGE_STRINGS)
        elif mode == "constant_vals":
            pool = [values[0]]
        elif mode == "duplicate_keys":
            pool = values[: max(1, min(2, len(values)))]
        else:
            pool = values
        indices = rng.integers(0, len(pool), size=n_rows)
        raw_vals = [pool[int(i)] for i in indices]
        if null_prob > 0.0:
            raw_vals = _apply_null_mask(raw_vals, rng, null_prob, is_numeric=False)
        return pd.Series(raw_vals, dtype="object")

    raise ValueError(f"Unsupported column dtype in schema: {dtype}")


def _build_dataframe(
    arg_schema: dict[str, Any],
    n_rows: int,
    rng: np.random.Generator,
    mode: str,
) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for col_name, col_spec in arg_schema["columns"].items():
        columns[col_name] = _generate_column(col_spec, n_rows, rng, mode)
    df = pd.DataFrame(columns)
    if mode == "non_default_index" and n_rows > 0:
        idx_vals = rng.choice(np.arange(100, 100 + n_rows * 10), size=n_rows, replace=False)
        df.index = pd.Index(idx_vals)
    return df


def _build_ndarray(
    arg_schema: dict[str, Any],
    n_rows: int,
    rng: np.random.Generator,
    mode: str,
) -> np.ndarray:
    ndim = int(arg_schema.get("ndim", 1))
    cols = int(arg_schema.get("cols", 4))
    lo = float(arg_schema.get("min", -10.0))
    hi = float(arg_schema.get("max", 100.0))
    shape = (n_rows,) if ndim == 1 else (n_rows, cols)
    if n_rows == 0:
        return np.empty(shape, dtype=np.float64)
    if mode == "constant_vals":
        return np.full(shape, (lo + hi) * 0.5, dtype=np.float64)
    if mode == "zeros_and_negatives":
        return rng.choice(np.array([lo, 0.0, 1.0, hi], dtype=np.float64), size=shape)
    return rng.uniform(lo, hi, size=shape)


def _generate_case_kwargs(
    input_schema: dict[str, Any],
    n_rows: int,
    seed: int,
    mode: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    kwargs: dict[str, Any] = {}
    for arg_name, arg_schema in input_schema.items():
        arg_type = arg_schema["type"]
        if arg_type == "dataframe":
            kwargs[arg_name] = _build_dataframe(arg_schema, n_rows, rng, mode)
        elif arg_type == "ndarray":
            kwargs[arg_name] = _build_ndarray(arg_schema, n_rows, rng, mode)
        elif arg_type == "scalar_float":
            kwargs[arg_name] = float(arg_schema.get("default", 1.0))
        elif arg_type == "scalar_int":
            kwargs[arg_name] = int(arg_schema.get("default", 1))
        else:
            raise ValueError(f"Unsupported arg schema type: {arg_type}")
    return kwargs


def generate_fast_cases(
    input_schema: dict[str, Any],
    *,
    base_seed: int = 42,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Generate 12 deterministic adversarial & edge-case inputs for Stage 1 fuzzing."""
    specs: list[tuple[str, int, str]] = [
        ("empty_0", 0, "random"),
        ("single_1", 1, "random"),
        ("all_nulls", 12, "all_nulls"),
        ("dense_nulls", 40, "dense_nulls"),
        ("duplicate_keys", 32, "duplicate_keys"),
        ("constant_vals", 25, "constant_vals"),
        ("zeros_and_negatives", 30, "zeros_and_negatives"),
        ("extreme_bounds", 24, "extreme_bounds"),
        ("unsorted_reverse", 40, "unsorted_reverse"),
        ("string_edge", 24, "string_edge"),
        ("non_default_index", 35, "non_default_index"),
        ("random_50", 50, "random"),
    ]
    names: list[str] = []
    cases: list[dict[str, Any]] = []
    for offset, (name, n_rows, mode) in enumerate(specs):
        names.append(name)
        cases.append(_generate_case_kwargs(input_schema, n_rows, base_seed + offset, mode))
    return names, cases


def generate_scale_case(
    input_schema: dict[str, Any],
    n_rows: int,
    *,
    seed: int = 10_000,
) -> dict[str, Any]:
    """Generate the large Stage 2 benchmark input matching schema and n_rows."""
    return _generate_case_kwargs(input_schema, n_rows, seed, mode="random")
