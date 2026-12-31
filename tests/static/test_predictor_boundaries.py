import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "jpg_compress"
PREDICTOR_MODULES = {
    "loco_i": SRC / "predictors" / "loco_i.py",
    "features": SRC / "predictors" / "features.py",
}
GOVERNING_ADRS = ("C-ADR-0002", "C-ADR-0004", "P-ADR-0001", "P-ADR-0006")
FORBIDDEN_IMPORT_ROOTS = frozenset({"entropy", "codecs", "cli", "benchmark"})
FLOAT_NAMES = frozenset(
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


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return modules


def _float_computation_violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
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


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(PREDICTOR_MODULES),
    ids=list(PREDICTOR_MODULES),
)
def test_predictor_module_docstring_cites_governing_adrs(module_name: str) -> None:
    path = PREDICTOR_MODULES[module_name]
    assert path.is_file()
    tree = ast.parse(path.read_text(encoding="utf-8"))

    docstring = ast.get_docstring(tree)

    assert docstring is not None
    for adr_id in GOVERNING_ADRS:
        assert adr_id in docstring


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(PREDICTOR_MODULES),
    ids=list(PREDICTOR_MODULES),
)
def test_predictor_modules_respect_package_direction(module_name: str) -> None:
    path = PREDICTOR_MODULES[module_name]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = _imported_modules(tree)

    forbidden = sorted(
        module
        for module in imports
        if module.startswith("jpg_compress.") and module.split(".")[1] in FORBIDDEN_IMPORT_ROOTS
    )

    assert forbidden == []


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(PREDICTOR_MODULES),
    ids=list(PREDICTOR_MODULES),
)
def test_predictor_modules_contain_no_float_computation(module_name: str) -> None:
    violations = _float_computation_violations(PREDICTOR_MODULES[module_name])

    assert violations == []
