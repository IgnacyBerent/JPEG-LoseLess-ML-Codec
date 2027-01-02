"""Static boundary checks for the training-only package."""

import ast
from pathlib import Path
from typing import Final

import pytest

from tests.static._ast_helpers import SRC, imported_layer, imported_modules, parse_module

TRAINING_DIR: Final = SRC / "training"
TRAINING_MODULES: Final = tuple(sorted(TRAINING_DIR.glob("*.py")))
GOVERNING_TRAINING_ADRS: Final = (
    "C-ADR-0004",
    "C-ADR-0005",
    "C-ADR-0006",
    "E-ADR-0004",
    "P-ADR-0001",
    "P-ADR-0002",
    "P-ADR-0005",
    "P-ADR-0006",
)
FORBIDDEN_TRAINING_LAYERS: Final = frozenset({"cli", "codecs", "benchmark"})


def _top_level_imported_modules(tree: ast.Module) -> set[str]:
    modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


@pytest.mark.static
def test_training_package_docstrings_cite_governing_adrs_passes() -> None:
    assert TRAINING_MODULES
    assert {
        "__init__.py",
        "__main__.py",
        "dataset.py",
        "linear.py",
        "linear_pipeline.py",
        "metrics.py",
        "pipeline.py",
        "split.py",
    } <= {path.name for path in TRAINING_MODULES}

    for path in TRAINING_MODULES:
        docstring = ast.get_docstring(parse_module(path))
        assert docstring is not None, f"{path.name} is missing a module docstring"
        for adr_id in GOVERNING_TRAINING_ADRS:
            assert adr_id in docstring, f"{path.name} docstring must cite {adr_id}"


@pytest.mark.static
def test_training_package_has_no_top_level_torch_imports_passes() -> None:
    violations = [
        f"{path.name}: top-level import {module}"
        for path in TRAINING_MODULES
        for module in sorted(_top_level_imported_modules(parse_module(path)))
        if module == "torch" or module.startswith("torch.")
    ]

    assert violations == []


@pytest.mark.static
@pytest.mark.parametrize("path", TRAINING_MODULES, ids=lambda path: path.name)
def test_training_modules_respect_package_direction_passes(path: Path) -> None:
    tree = parse_module(path)
    violations = sorted(
        module
        for module in imported_modules(tree)
        if imported_layer(module) in FORBIDDEN_TRAINING_LAYERS
    )

    assert violations == []


@pytest.mark.static
def test_training_entrypoint_top_level_imports_stay_lightweight_passes() -> None:
    path = TRAINING_DIR / "__main__.py"
    top_level = _top_level_imported_modules(parse_module(path))
    training_imports = sorted(
        module
        for module in top_level
        if module in {"torch", "sklearn"}
        or module.startswith(("jpg_compress.training", "torch.", "sklearn."))
    )

    assert training_imports == []
