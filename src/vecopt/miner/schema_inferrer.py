"""Deterministic AST-based schema inference turning MinedCandidate into TaskSpec."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

from vecopt.miner.ast_extractor import MinedCandidate
from vecopt.schemas import TaskSpec


@dataclass(slots=True)
class _ColHints:
    is_string: bool = False
    is_bool: bool = False
    is_int: bool = False
    is_float: bool = False
    uses_isna: bool = False
    cat_values: set[str] = field(default_factory=set)
    numeric_thresholds: list[float] = field(default_factory=list)


def _find_row_aliases(fn: ast.FunctionDef, df_param: str) -> set[str]:
    """Identify variables bound to DataFrames or rows via iterrows, iloc, copy, or apply lambdas."""
    aliases: set[str] = {df_param}
    for node in ast.walk(fn):
        if isinstance(node, ast.For):
            iter_src = ast.unparse(node.iter)
            if "iterrows" in iter_src and isinstance(node.target, ast.Tuple) and len(node.target.elts) == 2:
                second = node.target.elts[1]
                if isinstance(second, ast.Name):
                    aliases.add(second.id)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "apply"
            and node.args
            and isinstance(node.args[0], ast.Lambda)
            and node.args[0].args.args
        ):
            aliases.add(node.args[0].args.args[0].arg)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and isinstance(node.value, ast.Subscript):
                val_txt = ast.unparse(node.value.value)
                if val_txt.startswith((f"{df_param}.iloc", f"{df_param}.loc")):
                    aliases.add(tgt.id)
    # Also cover common local copy aliases like `out = df.copy()`
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            rhs = ast.unparse(node.value)
            if rhs.startswith(f"{df_param}.copy") or rhs == df_param:
                aliases.add(node.targets[0].id)
    return aliases


def _extract_subscript_col(node: ast.Subscript, aliases: set[str]) -> str | None:
    if (
        isinstance(node.value, ast.Name)
        and node.value.id in aliases
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value
    return None


def _collect_column_hints(fn: ast.FunctionDef, df_param: str) -> dict[str, _ColHints]:
    aliases = _find_row_aliases(fn, df_param)
    hints: dict[str, _ColHints] = {}
    pure_created_cols: set[str] = set()
    read_cols: set[str] = set()

    # Walk statements sequentially so `out['x'] = out['x'] + 1` still treats 'x' as an input.
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            for node in ast.walk(stmt.value):
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                    col = _extract_subscript_col(node, aliases)
                    if col and col not in pure_created_cols:
                        read_cols.add(col)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript):
                    col = _extract_subscript_col(tgt, aliases)
                    if col and col not in read_cols:
                        pure_created_cols.add(col)
        else:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                    col = _extract_subscript_col(node, aliases)
                    if col and col not in pure_created_cols:
                        read_cols.add(col)

    def ensure(col: str) -> _ColHints:
        return hints.setdefault(col, _ColHints())

    for col in read_cols:
        ensure(col)

    for node in ast.walk(fn):
        # String method signals on df['col']
        if isinstance(node, ast.Attribute) and node.attr in {"str", "split", "strip", "lower", "upper", "contains"}:
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Subscript):
                    col = _extract_subscript_col(sub, aliases)
                    if col and col not in pure_created_cols:
                        ensure(col).is_string = True

        # `.isin(['a', 'b'])` category signals
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "isin"
            and node.args
            and isinstance(node.args[0], (ast.List, ast.Tuple, ast.Set))
        ):
            str_vals = [
                elt.value
                for elt in node.args[0].elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            ]
            if str_vals:
                for sub in ast.walk(node.func.value):
                    if isinstance(sub, ast.Subscript):
                        col = _extract_subscript_col(sub, aliases)
                        if col and col not in pure_created_cols:
                            ensure(col).cat_values.update(str_vals)

        # Comparisons (`df['col'] == 'paid'`, `row['temp'] > 85.0`)
        if isinstance(node, ast.Compare) and len(node.comparators) == 1:
            left_cols = [
                _extract_subscript_col(s, aliases)
                for s in ast.walk(node.left)
                if isinstance(s, ast.Subscript)
            ]
            left_cols = [c for c in left_cols if c and c not in pure_created_cols]
            comp = node.comparators[0]
            if left_cols and isinstance(comp, ast.Constant):
                col_h = ensure(left_cols[0])
                if isinstance(comp.value, str):
                    col_h.cat_values.add(comp.value)
                elif isinstance(comp.value, bool):
                    col_h.is_bool = True
                elif isinstance(comp.value, int):
                    col_h.numeric_thresholds.append(float(comp.value))
                elif isinstance(comp.value, float):
                    col_h.is_float = True
                    col_h.numeric_thresholds.append(comp.value)

        # Numeric binary arithmetic
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Subscript):
                    col = _extract_subscript_col(sub, aliases)
                    if col and col not in pure_created_cols:
                        ensure(col).is_float = True

        # Null checks
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"isna", "notna", "isnull", "notnull", "fillna", "dropna", "isnan"}
        ):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Subscript):
                    col = _extract_subscript_col(sub, aliases)
                    if col and col not in pure_created_cols:
                        ensure(col).uses_isna = True

    return hints


def _hints_to_column_spec(hint: _ColHints) -> dict[str, Any]:
    if hint.cat_values:
        vals = sorted(hint.cat_values)
        if len(vals) == 1:
            vals.extend(["other_a", "other_b"])
        return {"dtype": "category", "values": vals, "nullable": hint.uses_isna}

    if hint.is_string:
        return {"dtype": "string", "nullable": True}

    if hint.is_bool and not hint.is_float and not hint.numeric_thresholds:
        return {"dtype": "bool", "nullable": False}

    if hint.numeric_thresholds:
        lo = min(hint.numeric_thresholds)
        hi = max(hint.numeric_thresholds)
        span = max(abs(hi - lo), 20.0)
        return {
            "dtype": "float64" if (hint.is_float or hint.uses_isna or not hint.is_int) else "int64",
            "min": round(lo - span * 0.5, 2),
            "max": round(hi + span * 0.5, 2),
            "nullable": hint.uses_isna,
        }

    return {"dtype": "float64", "min": -50.0, "max": 500.0, "nullable": hint.uses_isna}


def _infer_contract_flags(slow_code: str) -> tuple[bool, bool]:
    """Infer (ordered, check_index) cleanly from groupby/concat patterns."""
    if "groupby(" in slow_code and ("pd.DataFrame(" in slow_code or "as_index=False" in slow_code):
        return False, False
    if "ignore_index=True" in slow_code or "pd.concat(" in slow_code or "reset_index(" in slow_code:
        return True, False
    return True, True


def infer_task_spec(
    candidate: MinedCandidate,
    *,
    task_id: str,
    split: str = "train",
    scale_rows: int = 10_000,
) -> TaskSpec | None:
    """Infer a runnable TaskSpec from a MinedCandidate's AST column operations."""
    tree = ast.parse(candidate.slow_code)
    fn = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == candidate.entrypoint),
        None,
    )
    if fn is None:
        return None

    col_hints = _collect_column_hints(fn, candidate.df_param)
    if not col_hints:
        return None

    columns = {col: _hints_to_column_spec(h) for col, h in col_hints.items()}
    ordered, check_index = _infer_contract_flags(candidate.slow_code)
    safe_scale = 800 if candidate.category == "03_concat_loop" else scale_rows
    safe_id = re.sub(r"[^a-zA-Z0-9_]+", "_", task_id).strip("_")

    return TaskSpec(
        task_id=safe_id,
        category=candidate.category,
        entrypoint=candidate.entrypoint,
        slow_code=candidate.slow_code,
        input_schema={candidate.df_param: {"type": "dataframe", "columns": columns}},
        io_contract="pandas_df",
        ordered=ordered,
        check_index=check_index,
        scale_rows=safe_scale,
        split=split,
        source=candidate.source.source_kind,
        repo=candidate.source.repo,
        license=candidate.source.license_name,
        description=f"Mined from {candidate.source.repo}:{candidate.source.path}",
    )
