"""Static boundary checks for the linear predictor and training-only package."""

import ast
from pathlib import Path
from typing import Final

import pytest

from tests.static._ast_helpers import SRC, imported_layer, imported_modules, parse_module

LINEAR_MODULE: Final = SRC / "predictors" / "linear.py"
TRAINING_LINEAR_MODULE: Final = SRC / "training" / "linear.py"
TRAINING_INIT_MODULE: Final = SRC / "training" / "__init__.py"
COMPOSITION_MODULE: Final = SRC / "cli" / "composition.py"

GOVERNING_LINEAR_ADRS: Final = (
    "C-ADR-0004",
    "C-ADR-0005",
    "C-ADR-0006",
    "P-ADR-0001",
    "P-ADR-0002",
    "P-ADR-0005",
    "P-ADR-0006",
)
FORBIDDEN_INFERENCE_IMPORT_PREFIXES: Final = (
    "sklearn",
    "joblib",
    "jpg_compress.training",
    "io",
    "os",
    "pathlib",
    "pickle",
    "shutil",
    "socket",
    "subprocess",
    "tempfile",
    "torch",
    "urllib",
    "http",
    "requests",
)
FORBIDDEN_INFERENCE_LAYERS: Final = frozenset({"entropy", "codecs", "cli", "benchmark", "training"})
IO_FORBIDDEN_CALL_ATTRS: Final = frozenset(
    {
        "dump",
        "exists",
        "glob",
        "is_dir",
        "is_file",
        "iterdir",
        "load",
        "mkdir",
        "open",
        "popen",
        "read_bytes",
        "read_text",
        "resolve",
        "rglob",
        "stat",
        "system",
        "unlink",
        "write_bytes",
        "write_text",
    }
)
FLOAT_NAMES: Final = frozenset(
    {
        "float",
        "complex",
        "float16",
        "float32",
        "float64",
        "float128",
        "longdouble",
        "complex64",
        "complex128",
        "true_divide",
        "mean",
        "average",
        "std",
        "var",
    }
)


def _coefficient_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _float_violations(path: Path) -> list[str]:
    tree = parse_module(path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations.append(f"{path.name}:{node.lineno}: float literal")
        elif isinstance(node, ast.Name) and node.id in FLOAT_NAMES:
            violations.append(f"{path.name}:{node.lineno}: float name {node.id}")
        elif isinstance(node, ast.Attribute) and (
            node.attr in FLOAT_NAMES or node.attr.startswith(("float", "complex"))
        ):
            violations.append(f"{path.name}:{node.lineno}: float attribute {node.attr}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            violations.append(f"{path.name}:{node.lineno}: true division")
    return violations


class _LinearPredictorConstructionVisitor(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self._path = path
        self._function_stack: list[str] = []
        self.constructions: list[tuple[str, str]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function_stack.append(node.name)
        self.generic_visit(node)
        self._function_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function_stack.append(node.name)
        self.generic_visit(node)
        self._function_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        if _coefficient_name(node.func) == "LinearPredictor":
            enclosing = self._function_stack[-1] if self._function_stack else "<module>"
            self.constructions.append((self._path.relative_to(SRC).as_posix(), enclosing))
        self.generic_visit(node)


def _module_matches_prefix(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == prefix or module.startswith(f"{prefix}.") for prefix in prefixes)


@pytest.mark.static
def test_linear_predictor_imports_are_integer_only_without_ml_or_io_dependencies_passes() -> None:
    assert LINEAR_MODULE.is_file()
    tree = parse_module(LINEAR_MODULE)
    modules = imported_modules(tree)
    import_violations = sorted(
        module
        for module in modules
        if _module_matches_prefix(module, FORBIDDEN_INFERENCE_IMPORT_PREFIXES)
        or imported_layer(module) in FORBIDDEN_INFERENCE_LAYERS
    )
    predict_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "predict"
    ]
    io_calls = [
        f"{node.lineno}:{_coefficient_name(node.func)}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "open")
            or (isinstance(node.func, ast.Attribute) and node.func.attr in IO_FORBIDDEN_CALL_ATTRS)
        )
    ]

    assert import_violations == []
    assert _float_violations(LINEAR_MODULE) == []
    assert predict_calls == []
    assert io_calls == []


@pytest.mark.static
def test_deployed_inference_layers_do_not_import_training_sklearn_or_joblib_passes() -> None:
    violations: list[str] = []
    for layer in ("predictors", "entropy", "codecs", "format", "utils"):
        for path in sorted((SRC / layer).rglob("*.py")):
            for module in sorted(imported_modules(parse_module(path))):
                if module == "jpg_compress.training" or module.startswith("jpg_compress.training."):
                    violations.append(f"{path.relative_to(SRC).as_posix()}: imports {module}")
                if layer == "format" and module == "joblib":
                    continue
                if module == "sklearn" or module.startswith("sklearn.") or module == "joblib":
                    violations.append(f"{path.relative_to(SRC).as_posix()}: imports {module}")

    assert violations == []


@pytest.mark.static
def test_linear_modules_cite_governing_adrs_and_respect_package_direction_passes() -> None:
    for path in (LINEAR_MODULE, TRAINING_LINEAR_MODULE, TRAINING_INIT_MODULE, COMPOSITION_MODULE):
        assert path.is_file()
        docstring = ast.get_docstring(parse_module(path))
        assert docstring is not None, f"{path} is missing a module docstring"
        for adr_id in GOVERNING_LINEAR_ADRS:
            assert adr_id in docstring, f"{path} docstring must cite {adr_id}"

    linear_layers = {
        imported_layer(module)
        for module in imported_modules(parse_module(LINEAR_MODULE))
        if imported_layer(module) is not None
    }
    assert not (linear_layers & FORBIDDEN_INFERENCE_LAYERS)

    training_layers = {
        imported_layer(module)
        for module in imported_modules(parse_module(TRAINING_LINEAR_MODULE))
        if imported_layer(module) is not None
    }
    assert not (training_layers & {"cli", "codecs"})
    assert imported_modules(parse_module(TRAINING_INIT_MODULE)) == set()


@pytest.mark.static
def test_linear_predictor_is_constructed_only_by_registry_factory_passes() -> None:
    constructions: list[tuple[str, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        visitor = _LinearPredictorConstructionVisitor(path)
        visitor.visit(parse_module(path))
        constructions.extend(visitor.constructions)

    assert constructions == [("predictors/linear.py", "create_linear_predictor")]

    composition_modules = imported_modules(parse_module(COMPOSITION_MODULE))
    assert "jpg_compress.predictors.linear" not in composition_modules
    composition_tree = parse_module(COMPOSITION_MODULE)
    direct_calls = [
        node.lineno
        for node in ast.walk(composition_tree)
        if isinstance(node, ast.Call)
        and _coefficient_name(node.func) in {"LinearPredictor", "create_linear_predictor"}
    ]
    assert direct_calls == []
