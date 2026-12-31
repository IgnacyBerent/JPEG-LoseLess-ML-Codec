import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "jpg_compress"
FORMAT_DIR = SRC / "format"
FORMAT_MODULES = {
    path.relative_to(FORMAT_DIR).as_posix(): path for path in sorted(FORMAT_DIR.rglob("*.py"))
}
GOVERNING_ADRS = ("C-ADR-0003", "C-ADR-0004", "C-ADR-0006")
FORBIDDEN_IMPORT_ROOTS = frozenset({"predictors", "entropy", "codecs", "cli", "benchmark"})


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
@pytest.mark.parametrize(
    "module_name",
    list(FORMAT_MODULES),
    ids=list(FORMAT_MODULES),
)
def test_format_modules_cite_governing_adrs(module_name: str) -> None:
    path = FORMAT_MODULES[module_name]
    assert path.is_file()
    tree = ast.parse(path.read_text(encoding="utf-8"))

    docstring = ast.get_docstring(tree)

    assert docstring is not None
    for adr_id in GOVERNING_ADRS:
        assert adr_id in docstring


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(FORMAT_MODULES),
    ids=list(FORMAT_MODULES),
)
def test_format_modules_do_not_import_predictor_entropy_or_codec_layers(
    module_name: str,
) -> None:
    path = FORMAT_MODULES[module_name]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = _imported_modules(tree)

    forbidden = sorted(
        module
        for module in imports
        if module.startswith("jpg_compress.") and module.split(".")[1] in FORBIDDEN_IMPORT_ROOTS
    )

    assert forbidden == []
