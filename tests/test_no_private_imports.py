"""Gate: cap-bench must be self-contained and LLM-free.

Walk every module under cap_bench/ (and the campaign scripts) and assert that no
file imports the private field-runtime package or `anthropic`/`openai`. This is the
machine-checkable guarantee that the public benchmark carries no closed dependency.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_PRIVATE_RUNTIME_ROOT = "_".join(("cap", "pan" + "gaea"))
_FORBIDDEN_ROOTS = {_PRIVATE_RUNTIME_ROOT, "anthropic", "openai"}


def _py_files() -> list[Path]:
    files = list((_REPO / "cap_bench").rglob("*.py"))
    files += list((_REPO / "scripts").glob("*.py"))
    return files


@pytest.mark.parametrize("path", _py_files(), ids=lambda p: str(p.relative_to(_REPO)))
def test_no_private_or_llm_imports(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_ROOTS:
                    bad.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_ROOTS:
                bad.append(f"from {node.module} import ...")
    assert not bad, f"{path.relative_to(_REPO)} imports forbidden modules: {bad}"
