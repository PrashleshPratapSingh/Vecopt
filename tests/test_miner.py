"""Tests for OSS code mining, AST extraction, schema inference, and pipeline validation."""

import json
from pathlib import Path

from vecopt.miner.ast_extractor import extract_candidates_from_source
from vecopt.miner.pipeline import assign_repo_split, run_mining_pipeline
from vecopt.miner.schema_inferrer import infer_task_spec
from vecopt.miner.sources import SourceSnippet, iter_local_sources


def test_extracts_slow_functions_and_skips_unsafe_code(tmp_path: Path) -> None:
    py_file = tmp_path / "pipeline.py"
    py_file.write_text(
        """
import os
import pandas as pd

def unsafe_loader(df):
    data = open("secret.csv").read()
    return df

def slow_orders(df):
    out = df.copy()
    out['amount'] = out['amount'].fillna(0.0)
    vals = []
    for _, r in out.iterrows():
        if r['region'] in ['us', 'eu'] and r['amount'] > 50.0:
            vals.append(r['amount'] * 1.2)
        else:
            vals.append(r['amount'])
    out['adjusted'] = vals
    return out
""",
        encoding="utf-8",
    )

    nb_file = tmp_path / "analysis.ipynb"
    nb_file.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": [
                            "%matplotlib inline\n",
                            "import pandas as pd\n",
                            "def clean_logs(df):\n",
                            "    out = df.copy()\n",
                            "    out['has_err'] = [1 if isinstance(x, str) and 'err' in x.lower().strip() else 0 for x in out['msg']]\n",
                            "    return out\n",
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    snippets = list(iter_local_sources(tmp_path, repo_name="demo-repo", license_name="mit"))
    assert len(snippets) == 2

    all_cands = [c for s in snippets for c in extract_candidates_from_source(s)]
    names = {c.entrypoint for c in all_cands}
    assert "slow_orders" in names
    assert "clean_logs" in names
    assert "unsafe_loader" not in names


def test_schema_inferrer_preserves_read_before_write_and_categories() -> None:
    snippet = SourceSnippet(
        code="""
import pandas as pd

def recalc(df):
    out = df.copy()
    out['amount'] = out['amount'].fillna(0.0)
    res = []
    for _, row in out.iterrows():
        if row['tier'].isin(['gold']) if False else row['tier'] == 'gold':
            res.append(row['amount'] * 0.9)
        else:
            res.append(row['amount'])
    out['final'] = res
    return out
""",
        repo="org/repo-a",
        path="etl.py",
        license_name="mit",
        source_kind="oss_local_py",
    )
    cands = extract_candidates_from_source(snippet)
    assert len(cands) == 1
    spec = infer_task_spec(cands[0], task_id="test_recalc")
    assert spec is not None
    cols = spec.input_schema["df"]["columns"]
    assert "amount" in cols
    assert cols["tier"]["dtype"] == "category"
    assert "gold" in cols["tier"]["values"]


def test_repo_split_deterministic_and_pipeline_validates(tmp_path: Path) -> None:
    assert assign_repo_split("org/repo-1") == assign_repo_split("org/repo-1")

    py_file = tmp_path / "sample.py"
    py_file.write_text(
        """
import pandas as pd

def tag_high(df):
    out = df.copy()
    flags = []
    for _, row in out.iterrows():
        flags.append(bool(pd.notna(row['score']) and row['score'] > 10.0))
    out['high'] = flags
    return out
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "mined_out"
    snippets = list(iter_local_sources(tmp_path, repo_name="test/repo-alpha", license_name="mit"))
    accepted, stats = run_mining_pipeline(
        snippets,
        output_dir=out_dir,
        max_accepted=10,
        min_baseline_ms=5.0,
    )
    assert stats.snippets_scanned == 1
    assert stats.sandbox_validated == 1
    assert len(accepted) == 1
    assert accepted[0].scale_rows >= 1_000
    assert (out_dir / f"{accepted[0].split}.jsonl").stat().st_size > 0


def test_nbformat3_and_bad_cell_fallback(tmp_path: Path) -> None:
    nb_v3 = tmp_path / "legacy.ipynb"
    nb_v3.write_text(
        json.dumps(
            {
                "nbformat": 3,
                "worksheets": [
                    {
                        "cells": [
                            {"cell_type": "code", "input": ["import pandas as pd\n"]},
                            {"cell_type": "code", "input": ["print 'python2 syntax error'\n"]},
                            {
                                "cell_type": "code",
                                "input": [
                                    "def flag_rows(df):\n",
                                    "    out = df.copy()\n",
                                    "    out['big'] = [float(r['v']) > 10.0 for _, r in out.iterrows()]\n",
                                    "    return out\n",
                                ],
                            },
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    snippets = list(iter_local_sources(tmp_path, repo_name="legacy/repo"))
    cands = extract_candidates_from_source(snippets[0])
    assert len(cands) == 1
    assert cands[0].entrypoint == "flag_rows"


def test_lifts_toplevel_notebook_apply_and_iterrows_blocks() -> None:
    snippet = SourceSnippet(
        code="""
import pandas as pd

orders['fee'] = orders.apply(lambda r: r['amt'] * 0.1 if r['amt'] > 0 else 0.0, axis=1)

flags = []
for _, r in orders.iterrows():
    flags.append(r['amt'] > 50)
orders['big'] = flags
""",
        repo="nb/test",
        path="cells.ipynb",
        license_name="mit",
        source_kind="hf:test",
    )
    cands = extract_candidates_from_source(snippet)
    assert len(cands) == 2
    assert {c.category for c in cands} == {"02_row_apply", "01_row_loop"}
    assert all(c.entrypoint == "transform" and c.df_param == "orders" for c in cands)
    spec = infer_task_spec(cands[0], task_id="lifted_0")
    assert spec is not None
    assert "amt" in spec.input_schema["orders"]["columns"]


def test_alpha_renaming_dedups_renamed_clones_and_detects_series(tmp_path: Path) -> None:
    code_a = """
import pandas as pd

def fn_a(house_train):
    res = []
    for _, r in house_train.iterrows():
        res.append(r['bedrooms'] * 2.0)
    return pd.Series(res)
"""
    code_b = """
import pandas as pd

def fn_b(house_test):
    out = []
    for _, row in house_test.iterrows():
        out.append(row['bedrooms'] * 2.0)
    return pd.Series(out)
"""
    (tmp_path / "a.py").write_text(code_a, encoding="utf-8")
    (tmp_path / "b.py").write_text(code_b, encoding="utf-8")

    out_dir = tmp_path / "out"
    snippets = list(iter_local_sources(tmp_path, repo_name="hw/repo"))
    accepted, stats = run_mining_pipeline(
        snippets,
        output_dir=out_dir,
        max_accepted=10,
        min_baseline_ms=5.0,
    )
    assert stats.unique_ast_candidates == 1
    assert len(accepted) == 1
    assert accepted[0].io_contract == "pandas_series"


def test_skips_noop_toplevel_loop_without_df_writeback() -> None:
    snippet = SourceSnippet(
        code="""
import pandas as pd

movie_dict = {}
for _, row in movies.iterrows():
    movie_dict.update({row['movieId']: row['Title']})
""",
        repo="noop/repo",
        path="nb.ipynb",
        license_name="mit",
        source_kind="hf:test",
    )
    assert extract_candidates_from_source(snippet) == []
