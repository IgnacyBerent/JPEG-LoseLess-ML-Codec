"""Static boundary checks for the masked CNN predictor and its training-only helper."""

import ast
from pathlib import Path
from typing import Final

import pytest

from tests.static._ast_helpers import SRC, imported_layer, imported_modules, parse_module

MASKED_CNN_MODULE: Final = SRC / "predictors" / "masked_cnn.py"
TRAINING_MASKED_CNN_MODULE: Final = SRC / "training" / "masked_cnn.py"
TRAINING_INIT_MODULE: Final = SRC / "training" / "__init__.py"
PREDICTORS_INIT_MODULE: Final = SRC / "predictors" / "__init__.py"
COMPOSITION_MODULE: Final = SRC / "cli" / "composition.py"
GOVERNING_MASKED_CNN_ADRS: Final = (
    "C-ADR-0002",
    "C-ADR-0004",
    "C-ADR-0005",
    "C-ADR-0006",
    "P-ADR-0001",
    "P-ADR-0004",
    "P-ADR-0005",
    "P-ADR-0006",
)
FORBIDDEN_INFERENCE_IMPORT_PREFIXES: Final = (
    "sklearn",
    "joblib",
    "torch",
    "jpg_compress.training",
    "io",
    "os",
    "pathlib",
    "pickle",
    "shutil",
    "socket",
    "subprocess",
    "tempfile",
    "urllib",
    "http",
    "requests",
)
FORBIDDEN_INFERENCE_LAYERS: Final = frozenset({"entropy", "codecs", "cli", "benchmark", "training"})
FORBIDDEN_TRAINING_LAYERS: Final = frozenset({"cli", "codecs", "benchmark"})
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
TORCH_FORWARD_CALL_ATTRS: Final = frozenset(
    {
        "conv2d",
        "forward",
        "leaky_relu",
        "matmul",
        "relu",
        "softmax",
        "tensor",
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


def _top_level_imported_modules(tree: ast.Module) -> set[str]:
    modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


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


class _MaskedCNNPredictorConstructionVisitor(ast.NodeVisitor):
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
        if _coefficient_name(node.func) == "MaskedCNNPredictor":
            enclosing = self._function_stack[-1] if self._function_stack else "<module>"
            self.constructions.append((self._path.relative_to(SRC).as_posix(), enclosing))
        self.generic_visit(node)


def _module_matches_prefix(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == prefix or module.startswith(f"{prefix}.") for prefix in prefixes)


@pytest.mark.static
def test_masked_cnn_predictor_imports_are_integer_only_without_torch_ml_or_io_passes() -> None:
    assert MASKED_CNN_MODULE.is_file()
    tree = parse_module(MASKED_CNN_MODULE)
    modules = imported_modules(tree)
    import_violations = sorted(
        module
        for module in modules
        if _module_matches_prefix(module, FORBIDDEN_INFERENCE_IMPORT_PREFIXES)
        or imported_layer(module) in FORBIDDEN_INFERENCE_LAYERS
    )
    torch_forward_calls = [
        f"{node.lineno}:{_coefficient_name(node.func)}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in TORCH_FORWARD_CALL_ATTRS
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
    assert _float_violations(MASKED_CNN_MODULE) == []
    assert torch_forward_calls == []
    assert io_calls == []


@pytest.mark.static
def test_masked_cnn_facade_and_training_modules_lazy_import_torch_passes() -> None:
    for path in (
        MASKED_CNN_MODULE,
        PREDICTORS_INIT_MODULE,
        TRAINING_MASKED_CNN_MODULE,
        TRAINING_INIT_MODULE,
    ):
        assert path.is_file()
        tree = parse_module(path)
        top_level = _top_level_imported_modules(tree)
        assert not [
            module for module in top_level if module == "torch" or module.startswith("torch.")
        ]
        assert not [
            module
            for module in imported_modules(tree)
            if module == "torch" or module.startswith("torch.")
        ]


@pytest.mark.static
def test_masked_cnn_training_helper_is_isolated_from_deployed_inference_layers_passes() -> None:
    assert TRAINING_MASKED_CNN_MODULE.is_file()
    violations = [
        f"{path.relative_to(SRC).as_posix()}: imports {module}"
        for layer in ("predictors", "entropy", "codecs", "format", "utils")
        for path in sorted((SRC / layer).rglob("*.py"))
        for module in sorted(imported_modules(parse_module(path)))
        if module == "jpg_compress.training" or module.startswith("jpg_compress.training.")
    ]
    training_layers = {
        imported_layer(module)
        for module in imported_modules(parse_module(TRAINING_MASKED_CNN_MODULE))
        if imported_layer(module) is not None
    }

    assert violations == []
    assert not (training_layers & FORBIDDEN_TRAINING_LAYERS)
    assert imported_modules(parse_module(TRAINING_INIT_MODULE)) == set()


@pytest.mark.static
def test_masked_cnn_modules_cite_governing_adrs_and_respect_package_direction_passes() -> None:
    for path in (MASKED_CNN_MODULE, TRAINING_MASKED_CNN_MODULE, COMPOSITION_MODULE):
        assert path.is_file()
        docstring = ast.get_docstring(parse_module(path))
        assert docstring is not None, f"{path} is missing a module docstring"
        for adr_id in GOVERNING_MASKED_CNN_ADRS:
            assert adr_id in docstring, f"{path} docstring must cite {adr_id}"

    inference_layers = {
        imported_layer(module)
        for module in imported_modules(parse_module(MASKED_CNN_MODULE))
        if imported_layer(module) is not None
    }
    training_layers = {
        imported_layer(module)
        for module in imported_modules(parse_module(TRAINING_MASKED_CNN_MODULE))
        if imported_layer(module) is not None
    }

    assert not (inference_layers & FORBIDDEN_INFERENCE_LAYERS)
    assert not (training_layers & FORBIDDEN_TRAINING_LAYERS)


@pytest.mark.static
def test_masked_cnn_predictor_is_constructed_only_by_registry_factory_passes() -> None:
    constructions: list[tuple[str, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        visitor = _MaskedCNNPredictorConstructionVisitor(path)
        visitor.visit(parse_module(path))
        constructions.extend(visitor.constructions)

    assert constructions == [("predictors/masked_cnn.py", "create_masked_cnn_predictor")]

    composition_modules = imported_modules(parse_module(COMPOSITION_MODULE))
    assert "jpg_compress.predictors.masked_cnn" not in composition_modules
    composition_tree = parse_module(COMPOSITION_MODULE)
    direct_calls = [
        node.lineno
        for node in ast.walk(composition_tree)
        if isinstance(node, ast.Call)
        and _coefficient_name(node.func) in {"MaskedCNNPredictor", "create_masked_cnn_predictor"}
    ]
    assert direct_calls == []
