"""Tests for contract-aware DataFrame and array equivalence checking."""

import numpy as np
import pandas as pd
import polars as pl

from vecopt.sandbox.equivalence import check_outputs_equivalent


def test_equivalent_with_nan_and_float_tolerance() -> None:
    exp = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", None, "z"]})
    act = pd.DataFrame({"a": [1.0 + 1e-8, np.nan, 3.0], "b": ["x", None, "z"]})
    res = check_outputs_equivalent(exp, act, ordered=True, check_index=True)
    assert res.equivalent is True


def test_detects_nan_vs_zero_mismatch() -> None:
    exp = pd.DataFrame({"a": [1.0, np.nan]})
    act = pd.DataFrame({"a": [1.0, 0.0]})
    res = check_outputs_equivalent(exp, act)
    assert res.equivalent is False
    assert "numeric mismatch" in (res.reason or "")


def test_detects_index_mismatch_when_ordered() -> None:
    exp = pd.DataFrame({"a": [1, 2]}, index=[10, 20])
    act = pd.DataFrame({"a": [1, 2]}, index=[0, 1])
    assert check_outputs_equivalent(exp, act, ordered=True, check_index=True).equivalent is False
    assert check_outputs_equivalent(exp, act, ordered=True, check_index=False).equivalent is True


def test_unordered_contract_accepts_reordered_rows() -> None:
    exp = pd.DataFrame({"k": [2, 1], "v": [20.0, 10.0]})
    act = pd.DataFrame({"k": [1, 2], "v": [10.0, 20.0]})
    assert check_outputs_equivalent(exp, act, ordered=False, check_index=False).equivalent is True


def test_rejects_polars_return_under_pandas_contract() -> None:
    exp = pd.DataFrame({"a": [1, 2]})
    act = pl.DataFrame({"a": [1, 2]}).lazy()
    res = check_outputs_equivalent(exp, act, io_contract="pandas_df")
    assert res.equivalent is False
    assert "pandas.DataFrame" in (res.reason or "")


def test_pandas_series_contract() -> None:
    exp = pd.Series([1.0, np.nan, 3.0], index=[10, 20, 30])
    act = pd.Series([1.0, np.nan, 3.0], index=[10, 20, 30])
    wrong_idx = pd.Series([1.0, np.nan, 3.0], index=[0, 1, 2])
    assert check_outputs_equivalent(exp, act, io_contract="pandas_series").equivalent is True
    assert check_outputs_equivalent(exp, wrong_idx, io_contract="pandas_series").equivalent is False
