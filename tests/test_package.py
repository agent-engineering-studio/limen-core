from __future__ import annotations

import ast
from pathlib import Path

import limen_core

#: The application stands on this package, never the other way round.
FORBIDDEN = {"limen"}


def test_it_has_a_version() -> None:
    assert limen_core.__version__


def test_the_package_does_not_import_the_application() -> None:
    root = Path(limen_core.__file__).parent
    for file in root.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            for name in names:
                assert name.split(".")[0] not in FORBIDDEN, f"{file.name} imports {name}"
