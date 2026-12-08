"""Tests for the static AST security guard."""

from vecopt.sandbox.ast_guard import check_candidate_ast


def test_allows_safe_vectorized_imports() -> None:
    code = """
import math
import numpy as np
import pandas as pd
import polars as pl

def transform(df: pd.DataFrame) -> pd.DataFrame:
    return df.copy()
"""
    res = check_candidate_ast(code, entrypoint="transform")
    assert res.syntax_valid is True
    assert res.ast_valid is True
    assert res.violations == []


def test_blocks_forbidden_imports_and_relative_imports() -> None:
    for bad_import in ("import os", "import subprocess", "from sys import exit", "from . import foo"):
        code = f"{bad_import}\ndef transform(df):\n    return df\n"
        res = check_candidate_ast(code, entrypoint="transform")
        assert res.syntax_valid is True
        assert res.ast_valid is False


def test_blocks_eval_open_dunders_and_module_mutation() -> None:
    snippets = [
        "def transform(df):\n    return eval('1+1')\n",
        "def transform(df):\n    return open('x.txt').read()\n",
        "def transform(df):\n    return ().__class__.__base__.__subclasses__()\n",
        "def transform(df):\n    return transform.__globals__\n",
        "import pandas as pd\ndef transform(df):\n    pd.DataFrame = None\n    return df\n",
    ]
    for code in snippets:
        res = check_candidate_ast(code, entrypoint="transform")
        assert res.ast_valid is False


def test_detects_syntax_error_and_missing_entrypoint() -> None:
    bad_syntax = check_candidate_ast("def transform(:\n pass", entrypoint="transform")
    assert bad_syntax.syntax_valid is False
    assert bad_syntax.ast_valid is False

    missing_fn = check_candidate_ast("def other(df):\n    return df", entrypoint="transform")
    assert missing_fn.syntax_valid is True
    assert missing_fn.ast_valid is False
