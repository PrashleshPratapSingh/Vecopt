"""Source iterators for local repos, Jupyter notebooks, and Hugging Face code datasets."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "__pycache__", "node_modules", "build", "dist"}
)

PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "cc0-1.0",
        "unlicense",
    }
)


@dataclass(slots=True)
class SourceSnippet:
    """Raw Python source unit extracted from a file or notebook."""

    code: str
    repo: str
    path: str
    license_name: str | None
    source_kind: str


def extract_notebook_code(raw_ipynb: str) -> str:
    """Concatenate Python code cells from nbformat 3/4 .ipynb JSON, stripping magics."""
    doc = json.loads(raw_ipynb)
    if not isinstance(doc, dict):
        return ""

    cells: list[dict[str, Any]] = list(doc.get("cells") or [])
    for ws in doc.get("worksheets") or []:
        if isinstance(ws, dict):
            cells.extend(ws.get("cells") or [])

    chunks: list[str] = []
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source")
        if source is None:
            source = cell.get("input", "")
        text = "".join(source) if isinstance(source, list) else str(source)
        cleaned_lines = [
            line
            for line in text.splitlines()
            if not line.lstrip().startswith(("%", "!", "?"))
        ]
        if cleaned_lines:
            chunks.append("\n".join(cleaned_lines))
    return "\n\n".join(chunks)


def iter_local_sources(
    root_dir: Path,
    *,
    repo_name: str | None = None,
    license_name: str | None = None,
) -> Iterator[SourceSnippet]:
    """Yield Python code snippets from .py and .ipynb files under root_dir."""
    resolved_repo = repo_name or root_dir.name
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        base = Path(dirpath)
        for fname in sorted(filenames):
            fpath = base / fname
            rel_path = str(fpath.relative_to(root_dir))
            if fname.endswith(".py"):
                try:
                    text = fpath.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                yield SourceSnippet(
                    code=text,
                    repo=resolved_repo,
                    path=rel_path,
                    license_name=license_name,
                    source_kind="oss_local_py",
                )
            elif fname.endswith(".ipynb"):
                try:
                    raw = fpath.read_text(encoding="utf-8")
                    text = extract_notebook_code(raw)
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                    continue
                if text.strip():
                    yield SourceSnippet(
                        code=text,
                        repo=resolved_repo,
                        path=rel_path,
                        license_name=license_name,
                        source_kind="oss_local_ipynb",
                    )


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def _normalize_license(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        return str(raw[0]).lower() if raw else None
    return str(raw).strip().lower()


_ANTIPATTERN_SUBSTRINGS: tuple[str, ...] = (
    "iterrows",
    "itertuples",
    "axis=1",
    "axis = 1",
    "pd.concat",
    ".groupby(",
)


def iter_hf_jupyter_sources(
    *,
    dataset_name: str = "codeparrot/github-jupyter",
    split: str = "train",
    limit: int = 400,
    max_raw_stream: int = 5000,
    require_permissive_license: bool = True,
) -> Iterator[SourceSnippet]:
    """Stream real Jupyter/Python snippets matching slow Pandas idioms from HF Hub."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Miner dependency `datasets` is missing. Run `uv sync --extra miner` first."
        ) from exc

    stream = load_dataset(dataset_name, split=split, streaming=True)
    yielded = 0
    for idx, row in enumerate(stream):
        if yielded >= limit or idx >= max_raw_stream:
            break

        lic = _normalize_license(_first_present(row, ("license", "licenses")))
        if require_permissive_license and lic is not None and lic not in PERMISSIVE_LICENSES:
            continue

        raw_code = _first_present(row, ("content", "code", "notebook", "text"))
        if not isinstance(raw_code, str) or not raw_code.strip():
            continue

        # Fast raw substring filter before paying JSON decode overhead.
        if not any(tok in raw_code for tok in _ANTIPATTERN_SUBSTRINGS):
            continue

        # Support both raw .ipynb JSON strings and already-parsed Python cell text.
        if raw_code.lstrip().startswith("{") and ('"cells"' in raw_code[:800] or '"worksheets"' in raw_code[:800]):
            try:
                code = extract_notebook_code(raw_code)
            except (json.JSONDecodeError, TypeError):
                continue
        else:
            cleaned = [
                line
                for line in raw_code.splitlines()
                if not line.lstrip().startswith(("%", "!", "?"))
            ]
            code = "\n".join(cleaned)

        if not any(tok in code for tok in _ANTIPATTERN_SUBSTRINGS):
            continue

        repo = str(_first_present(row, ("repo_name", "max_stars_repo_name", "repo")) or f"hf_{idx}")
        path = str(_first_present(row, ("path", "max_stars_repo_path")) or f"nb_{idx}.ipynb")
        yielded += 1
        yield SourceSnippet(
            code=code,
            repo=repo,
            path=path,
            license_name=lic,
            source_kind=f"hf:{dataset_name}",
        )
