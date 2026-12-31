import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "jpg_compress"
PIXELS_MODULE = SRC / "utils" / "pixels.py"

CAUSAL_HELPERS = frozenset(
    {
        "extract_causal_sample",
        "extract_causal_neighborhood",
        "extract_causal_plane",
        "iter_traversal",
        "iter_channel_traversal",
    }
)
FORBIDDEN_IMPORT_ROOTS = frozenset({"predictors", "entropy", "codecs", "cli", "benchmark"})


def _module_defined_functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return modules


@pytest.mark.static
def test_shared_causal_helper_lives_in_utils() -> None:
    assert PIXELS_MODULE.is_file()
    assert PIXELS_MODULE.is_relative_to(SRC / "utils")
    assert _module_defined_functions(PIXELS_MODULE) >= CAUSAL_HELPERS


@pytest.mark.static
def test_causal_helpers_are_not_duplicated_outside_utils() -> None:
    definitions = {
        path.relative_to(SRC).as_posix(): CAUSAL_HELPERS & _module_defined_functions(path)
        for path in SRC.rglob("*.py")
    }

    outside_utils = {
        path: sorted(names)
        for path, names in definitions.items()
        if names and not path.startswith("utils/")
    }

    assert outside_utils == {}


@pytest.mark.static
def test_shared_causal_helper_imports_no_upper_layer_modules() -> None:
    tree = ast.parse(PIXELS_MODULE.read_text(encoding="utf-8"))
    imports = _imported_modules(tree)

    forbidden = sorted(
        module
        for module in imports
        if module.startswith("jpg_compress.") and module.split(".")[1] in FORBIDDEN_IMPORT_ROOTS
    )

    assert forbidden == []


@pytest.mark.static
def test_shared_causal_helper_docstring_cites_governing_adrs() -> None:
    tree = ast.parse(PIXELS_MODULE.read_text(encoding="utf-8"))

    docstring = ast.get_docstring(tree)

    assert docstring is not None
    assert "C-ADR-0002" in docstring
    assert "C-ADR-0004" in docstring
