"""Shared AST inspection helpers for static architecture tests."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "jpg_compress"


def parse_module(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
            if node.module == "jpg_compress":
                modules.update(f"jpg_compress.{alias.name}" for alias in node.names)
    return modules


def imported_names_from(tree: ast.AST, module_name: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module_name:
            names.update(alias.name for alias in node.names)
    return names


def module_defined_functions(path: Path) -> set[str]:
    tree = parse_module(path)
    return {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _is_final_annotation(annotation: ast.expr) -> bool:
    if isinstance(annotation, ast.Name):
        return annotation.id == "Final"
    if isinstance(annotation, ast.Attribute):
        return annotation.attr == "Final"
    if isinstance(annotation, ast.Subscript):
        return _is_final_annotation(annotation.value)
    return False


def module_final_assignments(path: Path) -> dict[str, ast.AnnAssign]:
    tree = parse_module(path)
    assignments: dict[str, ast.AnnAssign] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and _is_final_annotation(node.annotation)
        ):
            assignments[node.target.id] = node
    return assignments


def imported_layer(module: str) -> str | None:
    if not module.startswith("jpg_compress."):
        return None
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else None
