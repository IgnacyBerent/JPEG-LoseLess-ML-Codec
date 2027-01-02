"""Static boundary checks for model artifact modules."""

import ast
from pathlib import Path

import pytest

from tests.static._ast_helpers import SRC, imported_layer, imported_modules, parse_module

FORMAT_MODULES = tuple(sorted((SRC / "format").glob("*.py")))
ARTIFACT_AND_FACADE_MODULES = (
    SRC / "format" / "artifacts.py",
    SRC / "format" / "__init__.py",
    SRC / "models.py",
)
GOVERNING_ARTIFACT_ADRS = (
    "C-ADR-0003",
    "C-ADR-0004",
    "C-ADR-0006",
    "P-ADR-0001",
    "P-ADR-0005",
)
FORBIDDEN_LAYERS = frozenset({"predictors", "entropy", "codecs", "cli", "benchmark"})
METADATA_SCHEMA_CLASS_NAMES = frozenset(
    {"ModelBundleMetadataSchema", "ModelMetadata", "ModelMetadataSchema"}
)


class _ModuleScopeImportCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.modules: set[str] = set()
        self._function_depth = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1

    def visit_Import(self, node: ast.Import) -> None:
        if self._function_depth == 0:
            self.modules.update(alias.name for alias in node.names)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._function_depth == 0 and node.module is not None:
            self.modules.add(node.module)
        self.generic_visit(node)


def _module_scope_imports(path: Path) -> set[str]:
    collector = _ModuleScopeImportCollector()
    collector.visit(parse_module(path))
    return collector.modules


def _is_torch_module(module: str) -> bool:
    return module == "torch" or module.startswith("torch.")


@pytest.mark.static
def test_format_artifact_modules_do_not_import_processing_layers_passes() -> None:
    violations: list[str] = []
    for path in FORMAT_MODULES:
        relative = path.relative_to(SRC).as_posix()
        violations.extend(
            f"{relative}: imports {module}"
            for module in sorted(imported_modules(parse_module(path)))
            if imported_layer(module) in FORBIDDEN_LAYERS
        )

    assert violations == []


@pytest.mark.static
def test_model_artifact_modules_do_not_import_torch_at_module_scope_passes() -> None:
    violations = [
        f"{path.relative_to(SRC).as_posix()}: imports {module} at module scope"
        for path in ARTIFACT_AND_FACADE_MODULES
        for module in sorted(_module_scope_imports(path))
        if _is_torch_module(module)
    ]

    assert violations == []


@pytest.mark.static
def test_model_artifact_module_docstrings_cite_all_governing_adrs_passes() -> None:
    for path in ARTIFACT_AND_FACADE_MODULES:
        docstring = ast.get_docstring(parse_module(path))
        assert docstring is not None, f"{path} is missing a module docstring"
        for adr_id in GOVERNING_ARTIFACT_ADRS:
            assert adr_id in docstring, f"{path} docstring must cite {adr_id}"


@pytest.mark.static
def test_only_one_model_bundle_metadata_schema_exists_passes() -> None:
    definitions: dict[str, list[str]] = {}
    for path in sorted(SRC.rglob("*.py")):
        names = sorted(
            {
                node.name
                for node in ast.walk(parse_module(path))
                if isinstance(node, ast.ClassDef) and node.name in METADATA_SCHEMA_CLASS_NAMES
            }
        )
        if names:
            definitions[path.relative_to(SRC).as_posix()] = names

    assert definitions == {"contracts.py": ["ModelBundleMetadataSchema"]}

    models_tree = parse_module(SRC / "models.py")
    aliases = [
        node
        for node in models_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "ModelMetadata" for target in node.targets
        )
    ]
    assert len(aliases) == 1
    alias_value = aliases[0].value
    assert isinstance(alias_value, ast.Name)
    assert alias_value.id == "ModelBundleMetadataSchema"
