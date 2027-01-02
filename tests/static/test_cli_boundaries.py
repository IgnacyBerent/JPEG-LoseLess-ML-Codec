"""Static boundary, print/exit and ADR citation checks for CLI modules."""

import ast
from pathlib import Path
from typing import Final

import pytest

from tests.static._ast_helpers import SRC, imported_modules, parse_module

CLI_DIR: Final = SRC / "cli"
CLI_MODULES: Final = tuple(sorted(CLI_DIR.glob("*.py")))
PRINT_ALLOWED_MODULES: Final = frozenset(
    {
        CLI_DIR / "main.py",
        CLI_DIR / "benchmark.py",
    }
)
EXIT_ALLOWED_MODULES: Final = frozenset(
    {
        CLI_DIR / "main.py",
        CLI_DIR / "benchmark.py",
        SRC / "__main__.py",
    }
)
CLI_WIRING_MODULES: Final = (
    CLI_DIR / "__init__.py",
    CLI_DIR / "main.py",
    CLI_DIR / "application.py",
    SRC / "__main__.py",
)
FORBIDDEN_WIRING_IMPORT_PREFIXES: Final = (
    "jpg_compress.predictors",
    "jpg_compress.entropy",
    "jpg_compress.codecs",
    "jpg_compress.format",
)
GOVERNING_ADRS: Final = ("C-ADR-0001", "C-ADR-0003", "C-ADR-0006")
CLI_DOCSTRING_MODULES: Final = (
    CLI_DIR / "main.py",
    CLI_DIR / "application.py",
    CLI_DIR / "composition.py",
    CLI_DIR / "__init__.py",
    SRC / "__main__.py",
)


def _is_system_exit_expression(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "SystemExit"
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "SystemExit"
    )


def _print_and_exit_lines(path: Path) -> tuple[list[int], list[int]]:
    tree = parse_module(path)
    print_lines: list[int] = []
    exit_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "print":
                print_lines.append(node.lineno)
            elif isinstance(func, ast.Attribute) and func.attr == "exit":
                exit_lines.append(node.lineno)
        elif (
            isinstance(node, ast.Raise)
            and node.exc is not None
            and _is_system_exit_expression(node.exc)
        ):
            exit_lines.append(node.lineno)
    return print_lines, exit_lines


@pytest.mark.static
def test_cli_print_and_exit_boundaries_stay_in_entry_modules_passes() -> None:
    violations: list[str] = []
    modules = (*CLI_MODULES, SRC / "__main__.py")
    for path in modules:
        relative = path.relative_to(SRC).as_posix()
        print_lines, exit_lines = _print_and_exit_lines(path)
        if path not in PRINT_ALLOWED_MODULES:
            violations.extend(f"{relative}:{line}: print" for line in print_lines)
        if path not in EXIT_ALLOWED_MODULES:
            violations.extend(f"{relative}:{line}: exit" for line in exit_lines)

    assert violations == []


@pytest.mark.static
def test_cli_wiring_modules_avoid_direct_concrete_layer_imports_passes() -> None:
    violations: list[str] = []
    for path in CLI_WIRING_MODULES:
        assert path.is_file()
        relative = path.relative_to(SRC).as_posix()
        violations.extend(
            f"{relative}: imports {module}"
            for module in sorted(imported_modules(parse_module(path)))
            if any(
                module == prefix or module.startswith(f"{prefix}.")
                for prefix in FORBIDDEN_WIRING_IMPORT_PREFIXES
            )
        )

    assert violations == []


@pytest.mark.static
def test_cli_module_docstrings_cite_governing_adrs_passes() -> None:
    for path in CLI_DOCSTRING_MODULES:
        assert path.is_file()
        docstring = ast.get_docstring(parse_module(path))
        assert docstring is not None, f"{path.name} is missing a module docstring"
        for adr_id in GOVERNING_ADRS:
            assert adr_id in docstring, f"{path.name} docstring must cite {adr_id}"
