"""Static AST safety guard for untrusted candidate Python code."""

from __future__ import annotations

import ast
from dataclasses import dataclass

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "collections",
        "datetime",
        "functools",
        "itertools",
        "math",
        "numpy",
        "pandas",
        "polars",
        "pyarrow",
        "re",
        "statistics",
        "typing",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__import__",
        "breakpoint",
        "compile",
        "ctypes",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "gc",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "os",
        "quit",
        "setattr",
        "socket",
        "subprocess",
        "sys",
        "vars",
    }
)

FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__closure__",
        "__code__",
        "__dict__",
        "__globals__",
        "__mro__",
        "__subclasses__",
    }
)


@dataclass(slots=True)
class AstCheckResult:
    """Outcome of static AST inspection."""

    syntax_valid: bool
    ast_valid: bool
    violations: list[str]


class _SecurityVisitor(ast.NodeVisitor):
    """AST visitor collecting import, builtin, dunder, module-mutation, and entrypoint checks."""

    def __init__(self, entrypoint: str) -> None:
        self.entrypoint = entrypoint
        self.violations: list[str] = []
        self.found_entrypoint = False
        self.imported_aliases: set[str] = set()

    def _check_attr_mutation(self, target: ast.AST) -> None:
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and (
                target.value.id in self.imported_aliases
                or target.value.id in ALLOWED_IMPORT_ROOTS
            )
        ):
            self.violations.append(
                f"Mutating imported module attribute is disallowed: {target.value.id}.{target.attr}"
            )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                self.violations.append(f"Disallowed import: {alias.name}")
            bound_name = alias.asname or root
            self.imported_aliases.add(bound_name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0 or not node.module:
            self.violations.append("Relative imports are disallowed")
        else:
            root = node.module.split(".", 1)[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                self.violations.append(f"Disallowed import-from: {node.module}")
            for alias in node.names:
                self.imported_aliases.add(alias.asname or alias.name)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._check_attr_mutation(target)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._check_attr_mutation(node.target)
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            self._check_attr_mutation(target)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES:
            self.violations.append(f"Forbidden symbol: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in FORBIDDEN_DUNDER_ATTRS:
            self.violations.append(f"Forbidden attribute access: {node.attr}")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name == self.entrypoint:
            self.found_entrypoint = True
        self.generic_visit(node)


def check_candidate_ast(code: str, entrypoint: str) -> AstCheckResult:
    """Validate candidate syntax, import allowlist, forbidden symbols, and entrypoint."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return AstCheckResult(
            syntax_valid=False,
            ast_valid=False,
            violations=[f"SyntaxError at line {exc.lineno}: {exc.msg}"],
        )

    visitor = _SecurityVisitor(entrypoint=entrypoint)
    visitor.visit(tree)

    if not visitor.found_entrypoint:
        visitor.violations.append(f"Missing required top-level function '{entrypoint}'")

    return AstCheckResult(
        syntax_valid=True,
        ast_valid=len(visitor.violations) == 0,
        violations=visitor.violations,
    )
