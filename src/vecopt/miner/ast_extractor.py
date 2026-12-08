"""AST extraction and anti-pattern classification for mined Python functions."""

from __future__ import annotations

import ast
import builtins
import hashlib
import warnings
from dataclasses import dataclass

from vecopt.miner.sources import SourceSnippet
from vecopt.sandbox.ast_guard import ALLOWED_IMPORT_ROOTS, check_candidate_ast

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))


@dataclass(slots=True)
class MinedCandidate:
    """Extracted standalone slow function with provenance and canonical AST hash."""

    entrypoint: str
    category: str
    df_param: str
    slow_code: str
    ast_hash: str
    source: SourceSnippet


def _collect_imports(tree: ast.Module) -> tuple[dict[str, str], set[str]]:
    """Map bound import aliases to clean import lines for allowed modules."""
    alias_to_stmt: dict[str, str] = {}
    disallowed: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                bound = alias.asname or root
                if root in ALLOWED_IMPORT_ROOTS:
                    stmt = (
                        f"import {alias.name} as {alias.asname}"
                        if alias.asname
                        else f"import {alias.name}"
                    )
                    alias_to_stmt[bound] = stmt
                else:
                    disallowed.add(bound)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            root = node.module.split(".", 1)[0]
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                if root in ALLOWED_IMPORT_ROOTS:
                    part = f"{alias.name} as {alias.asname}" if alias.asname else alias.name
                    alias_to_stmt[bound] = f"from {node.module} import {part}"
                else:
                    disallowed.add(bound)
    return alias_to_stmt, disallowed


def _collect_bound_names(fn: ast.FunctionDef) -> set[str]:
    """Collect parameter names (including nested lambdas/defs), assignments, and loop vars."""
    bound: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                bound.add(arg.arg)
            if node.args.vararg:
                bound.add(node.args.vararg.arg)
            if node.args.kwarg:
                bound.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            bound.add(node.target.id)
    return bound


def _referenced_free_names(fn: ast.FunctionDef) -> set[str]:
    """Find names loaded inside fn that are not bound locally or by builtins."""
    bound = _collect_bound_names(fn)
    free: set[str] = set()
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id not in bound
            and node.id not in _BUILTIN_NAMES
            and node.id != fn.name
        ):
            free.add(node.id)
    return free


def _is_attr_call(node: ast.AST, attrs: set[str] | frozenset[str]) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in attrs
    )


def _has_loop_concat_or_loc_append(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if not isinstance(node, (ast.For, ast.While)):
            continue
        for inner in ast.walk(node):
            if _is_attr_call(inner, {"concat"}):
                return True
            if isinstance(inner, ast.Assign):
                for target in inner.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "loc"
                    ):
                        return True
    return False


def _has_groupby_udf_or_loop(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if (
            _is_attr_call(node, {"apply"})
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and _is_attr_call(node.func.value, {"groupby"})
        ):
            return True
        if isinstance(node, ast.For) and any(
            _is_attr_call(sub, {"groupby"}) for sub in ast.walk(node.iter)
        ):
            return True
    return False


def _has_row_loop(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if _is_attr_call(node, {"iterrows", "itertuples"}):
            return True
        if isinstance(node, ast.For) and any(
            isinstance(inner, ast.Attribute) and inner.attr in {"iloc", "iat", "at"}
            for inner in ast.walk(node)
        ):
            return True
    return False


def _has_row_apply(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and _is_attr_call(node, {"apply"}):
            for kw in node.keywords:
                if (
                    kw.arg == "axis"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value in (1, "columns")
                ):
                    return True
    return False


def _has_string_loop(fn: ast.FunctionDef) -> bool:
    str_methods = {"split", "strip", "replace", "search", "match", "findall"}
    for node in ast.walk(fn):
        if isinstance(node, (ast.For, ast.ListComp)) and any(
            _is_attr_call(inner, str_methods) for inner in ast.walk(node)
        ):
            return True
    return False


def _has_rolling_state_loop(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if not isinstance(node, ast.For):
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Subscript)
                and isinstance(inner.slice, ast.BinOp)
                and isinstance(inner.slice.op, ast.Sub)
            ):
                return True
            if _is_attr_call(inner, {"tolist"}):
                return True
    return False


def classify_antipattern(fn: ast.FunctionDef) -> str | None:
    """Classify a slow Python/Pandas function into one of the 6 vecopt categories."""
    if _has_loop_concat_or_loc_append(fn):
        return "03_concat_loop"
    if _has_groupby_udf_or_loop(fn):
        return "04_groupby_udf"
    if _has_row_loop(fn):
        return "01_row_loop"
    if _has_row_apply(fn):
        return "02_row_apply"
    if _has_string_loop(fn):
        return "06_string_parse"
    if _has_rolling_state_loop(fn):
        return "05_rolling_state"
    return None


class _AlphaRenamer(ast.NodeTransformer):
    """Canonicalize variable names and argument names for structural deduplication."""

    def __init__(self, preserved: set[str]) -> None:
        self.preserved = preserved
        self.mapping: dict[str, str] = {}

    def _canon(self, name: str) -> str:
        if name in self.preserved:
            return name
        if name not in self.mapping:
            self.mapping[name] = f"_v{len(self.mapping)}"
        return self.mapping[name]

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.arg = self._canon(node.arg)
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self._canon(node.id)
        return node


def _normalized_ast_hash(fn: ast.FunctionDef, preserved_names: set[str] | None = None) -> str:
    """Hash function AST ignoring function name, variable renames, and formatting."""
    import copy

    clone = copy.deepcopy(fn)
    clone.name = "_fn"
    clone.decorator_list = []
    clone.returns = None
    clone.type_comment = None
    preserved = set(_BUILTIN_NAMES) | (preserved_names or set())
    canonical = _AlphaRenamer(preserved).visit(clone)
    ast.fix_missing_locations(canonical)
    dump = ast.dump(canonical, include_attributes=False)
    return hashlib.sha256(dump.encode("utf-8")).hexdigest()[:16]


def _has_value_return(fn: ast.FunctionDef) -> bool:
    return any(isinstance(node, ast.Return) and node.value is not None for node in ast.walk(fn))


def _guess_df_param_from_stmts(stmts: list[ast.stmt]) -> str | None:
    """Identify the likely DataFrame variable targeted by top-level statements."""
    for stmt in stmts:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                return tgt.value.id
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"iterrows", "itertuples", "apply", "groupby"}
                and isinstance(node.func.value, ast.Name)
            ):
                return node.func.value.id
    return None


def _mutates_df_var(stmts: list[ast.stmt], df_var: str) -> bool:
    """Ensure lifted top-level blocks actually write back to df_var (preventing dead-code no-ops)."""
    for stmt in stmts:
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Assign):
                continue
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == df_var:
                    return True
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == df_var
                ):
                    return True
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.value, ast.Attribute)
                    and isinstance(tgt.value.value, ast.Name)
                    and tgt.value.value.id == df_var
                ):
                    return True
    return False


def _lift_toplevel_blocks(
    tree: ast.Module,
    raw_source: str,
    snippet: SourceSnippet,
    alias_to_stmt: dict[str, str],
    disallowed_aliases: set[str],
) -> list[MinedCandidate]:
    """Lift self-contained top-level cell statements/loops into `def transform(df):`."""
    candidates: list[MinedCandidate] = []
    stmts = tree.body
    idx = 0
    while idx < len(stmts):
        stmt = stmts[idx]
        window: list[ast.stmt] | None = None

        # Pattern A: single top-level assignment `df['col'] = df.apply(..., axis=1)` or listcomp
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Subscript):
            window = [stmt]
            idx += 1
        # Pattern B: optional `acc = []` + `for ...` + optional trailing `df['col'] = acc`
        elif (
            idx + 1 < len(stmts)
            and isinstance(stmt, ast.Assign)
            and isinstance(stmts[idx + 1], ast.For)
        ):
            end = idx + 2
            if end < len(stmts) and isinstance(stmts[end], ast.Assign):
                end += 1
            window = stmts[idx:end]
            idx = end
        # Pattern C: standalone top-level `for` loop operating on a DataFrame
        elif isinstance(stmt, ast.For):
            window = [stmt]
            idx += 1
        else:
            idx += 1
            continue

        df_var = _guess_df_param_from_stmts(window)
        if not df_var or df_var in alias_to_stmt or df_var in _BUILTIN_NAMES:
            continue
        if not _mutates_df_var(window, df_var):
            continue

        block_lines: list[str] = []
        for s in window:
            seg = ast.get_source_segment(raw_source, s)
            if not seg:
                block_lines = []
                break
            block_lines.append(seg)
        if not block_lines:
            continue

        body_src = "\n".join(block_lines)
        indented = "\n".join(f"    {line}" if line.strip() else "" for line in body_src.splitlines())
        synthetic_fn_src = f"def transform({df_var}):\n    {df_var} = {df_var}.copy()\n{indented}\n    return {df_var}\n"

        try:
            fn_tree = ast.parse(synthetic_fn_src)
        except SyntaxError:
            continue
        fn_node = fn_tree.body[0]
        if not isinstance(fn_node, ast.FunctionDef):
            continue

        category = classify_antipattern(fn_node)
        if category is None:
            continue

        free_names = _referenced_free_names(fn_node)
        if free_names & disallowed_aliases or not free_names.issubset(alias_to_stmt.keys()):
            continue

        import_lines = sorted({alias_to_stmt[name] for name in free_names})
        slow_code = ("\n".join(import_lines) + "\n\n" if import_lines else "") + synthetic_fn_src
        if not check_candidate_ast(slow_code, entrypoint="transform").ast_valid:
            continue

        candidates.append(
            MinedCandidate(
                entrypoint="transform",
                category=category,
                df_param=df_var,
                slow_code=slow_code,
                ast_hash=_normalized_ast_hash(fn_node, set(alias_to_stmt.keys())),
                source=snippet,
            )
        )

    return candidates


def _extract_from_module(
    tree: ast.Module,
    raw_source: str,
    snippet: SourceSnippet,
    extra_imports: dict[str, str] | None = None,
    extra_disallowed: set[str] | None = None,
) -> list[MinedCandidate]:
    alias_to_stmt, disallowed_aliases = _collect_imports(tree)
    if extra_imports:
        merged = dict(extra_imports)
        merged.update(alias_to_stmt)
        alias_to_stmt = merged
    if extra_disallowed:
        disallowed_aliases = disallowed_aliases | extra_disallowed

    candidates: list[MinedCandidate] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.decorator_list:
            continue
        required_pos = len(node.args.args) - len(node.args.defaults)
        if required_pos != 1 or node.args.kwonlyargs or node.args.vararg or node.args.kwarg:
            continue
        if not _has_value_return(node):
            continue

        category = classify_antipattern(node)
        if category is None:
            continue

        free_names = _referenced_free_names(node)
        if free_names & disallowed_aliases or not free_names.issubset(alias_to_stmt.keys()):
            continue

        import_lines = sorted({alias_to_stmt[name] for name in free_names})
        fn_source = ast.get_source_segment(raw_source, node)
        if not fn_source:
            continue

        slow_code = (
            ("\n".join(import_lines) + "\n\n" if import_lines else "") + fn_source.strip() + "\n"
        )
        ast_res = check_candidate_ast(slow_code, entrypoint=node.name)
        if not ast_res.ast_valid:
            continue

        candidates.append(
            MinedCandidate(
                entrypoint=node.name,
                category=category,
                df_param=node.args.args[0].arg,
                slow_code=slow_code,
                ast_hash=_normalized_ast_hash(node, set(alias_to_stmt.keys())),
                source=snippet,
            )
        )

    candidates.extend(
        _lift_toplevel_blocks(tree, raw_source, snippet, alias_to_stmt, disallowed_aliases)
    )
    return candidates


def extract_candidates_from_source(snippet: SourceSnippet) -> list[MinedCandidate]:
    """Extract self-contained slow DataFrame functions from a source snippet."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(snippet.code)
            return _extract_from_module(tree, snippet.code, snippet)
        except SyntaxError:
            # Fallback for multi-cell notebooks where one Python-2/magic cell breaks whole-file parse.
            accumulated_imports: dict[str, str] = {}
            accumulated_disallowed: set[str] = set()
            candidates: list[MinedCandidate] = []
            for chunk in snippet.code.split("\n\n"):
                if not chunk.strip():
                    continue
                try:
                    sub_tree = ast.parse(chunk)
                except SyntaxError:
                    continue
                imp, dis = _collect_imports(sub_tree)
                accumulated_imports.update(imp)
                accumulated_disallowed.update(dis)
                candidates.extend(
                    _extract_from_module(
                        sub_tree,
                        chunk,
                        snippet,
                        extra_imports=accumulated_imports,
                        extra_disallowed=accumulated_disallowed,
                    )
                )
            return candidates
