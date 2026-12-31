import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "jpg_compress"
MAPPERS_MODULE = SRC / "entropy" / "mappers.py"
CONTEXT_MODULE = SRC / "entropy" / "context.py"
BASE_MODULE = SRC / "entropy" / "base.py"
GOLOMB_RICE_MODULE = SRC / "entropy" / "golomb_rice.py"
FACADE_MODULE = SRC / "entropy" / "facade.py"

EXPECTED_MAPPER_IDS = {
    "ZIGZAG_MAPPER_ID": "zigzag",
    "HYBRID_TOKEN_MAPPER_ID": "hybrid_token",
}
EXPECTED_BACKEND_IDS = {
    "GOLOMB_RICE_BACKEND_ID": "golomb_rice",
    "GOLOMB_RICE_MAPPER_ID": "zigzag",
}
EXPECTED_CONTEXT_MODEL_ID = "shared_causal"
GOVERNING_ADRS = {
    "base": (
        BASE_MODULE,
        ("E-ADR-0001", "E-ADR-0004", "E-ADR-0005"),
    ),
    "mappers": (
        MAPPERS_MODULE,
        ("C-ADR-0004", "E-ADR-0001", "E-ADR-0004"),
    ),
    "context": (
        CONTEXT_MODULE,
        ("C-ADR-0002", "C-ADR-0004", "E-ADR-0001", "E-ADR-0004"),
    ),
    "golomb_rice": (
        GOLOMB_RICE_MODULE,
        ("E-ADR-0001", "E-ADR-0004", "E-ADR-0005"),
    ),
    "facade": (
        FACADE_MODULE,
        (
            "C-ADR-0001",
            "C-ADR-0003",
            "C-ADR-0004",
            "E-ADR-0001",
            "E-ADR-0004",
            "E-ADR-0005",
        ),
    ),
}
MODULE_PATHS = {
    "base": BASE_MODULE,
    "mappers": MAPPERS_MODULE,
    "context": CONTEXT_MODULE,
    "golomb_rice": GOLOMB_RICE_MODULE,
    "facade": FACADE_MODULE,
}
CONCRETE_COMPONENT_CLASSES = frozenset(
    {
        "ContextModel",
        "GolombRiceBackend",
        "ZigzagMapper",
        "HybridTokenMapper",
    }
)
FORBIDDEN_IMPORT_ROOTS = frozenset({"predictors", "codecs", "cli", "benchmark"})
REQUIRED_CAUSAL_HELPERS = frozenset({"extract_causal_neighborhood", "extract_causal_plane"})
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


def _is_final_annotation(annotation: ast.expr) -> bool:
    if isinstance(annotation, ast.Name):
        return annotation.id == "Final"
    if isinstance(annotation, ast.Attribute):
        return annotation.attr == "Final"
    if isinstance(annotation, ast.Subscript):
        return _is_final_annotation(annotation.value)
    return False


def _module_final_assignments(path: Path) -> dict[str, ast.AnnAssign]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assignments: dict[str, ast.AnnAssign] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and _is_final_annotation(node.annotation)
        ):
            assignments[node.target.id] = node
    return assignments


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return modules


def _imported_names_from(tree: ast.AST, module_name: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module_name:
            names.update(alias.name for alias in node.names)
    return names


def _concrete_construction_violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        else:
            continue
        if name in CONCRETE_COMPONENT_CLASSES or name.endswith(("Backend", "Mapper")):
            violations.append(f"{path.name}:{node.lineno}: constructs concrete component {name}")
    return violations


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
def test_mapper_stable_ids_are_module_level_final_wire_constants() -> None:
    assignments = _module_final_assignments(MAPPERS_MODULE)

    for name, expected_value in EXPECTED_MAPPER_IDS.items():
        assert name in assignments, f"{name} must be a module-level Final constant"
        value = assignments[name].value
        assert isinstance(value, ast.Constant)
        assert value.value == expected_value


@pytest.mark.static
def test_golomb_rice_stable_ids_are_module_level_final_wire_constants() -> None:
    assignments = _module_final_assignments(GOLOMB_RICE_MODULE)

    for name, expected_value in EXPECTED_BACKEND_IDS.items():
        assert name in assignments, f"{name} must be a module-level Final constant"
        value = assignments[name].value
        assert isinstance(value, ast.Constant)
        assert value.value == expected_value


@pytest.mark.static
def test_context_model_id_is_module_level_final_wire_constant() -> None:
    assignments = _module_final_assignments(CONTEXT_MODULE)

    assert "CONTEXT_MODEL_ID" in assignments
    value = assignments["CONTEXT_MODEL_ID"].value
    assert isinstance(value, ast.Constant)
    assert value.value == EXPECTED_CONTEXT_MODEL_ID


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(GOVERNING_ADRS),
    ids=list(GOVERNING_ADRS),
)
def test_entropy_modules_cite_governing_adrs(module_name: str) -> None:
    path, required_adrs = GOVERNING_ADRS[module_name]
    assert path.is_file()
    tree = ast.parse(path.read_text(encoding="utf-8"))

    docstring = ast.get_docstring(tree)

    assert docstring is not None
    for adr_id in required_adrs:
        assert adr_id in docstring


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(MODULE_PATHS),
    ids=list(MODULE_PATHS),
)
def test_entropy_modules_respect_package_direction(module_name: str) -> None:
    tree = ast.parse(MODULE_PATHS[module_name].read_text(encoding="utf-8"))
    imports = _imported_modules(tree)

    forbidden = sorted(
        module
        for module in imports
        if module.startswith("jpg_compress.") and module.split(".")[1] in FORBIDDEN_IMPORT_ROOTS
    )

    assert forbidden == []


@pytest.mark.static
def test_context_model_uses_shared_utils_causal_helpers() -> None:
    tree = ast.parse(CONTEXT_MODULE.read_text(encoding="utf-8"))

    imported_names = _imported_names_from(tree, "jpg_compress.utils.pixels")

    assert imported_names >= REQUIRED_CAUSAL_HELPERS


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(MODULE_PATHS),
    ids=list(MODULE_PATHS),
)
def test_entropy_modules_contain_no_float_computation(module_name: str) -> None:
    assert _float_computation_violations(MODULE_PATHS[module_name]) == []


@pytest.mark.static
def test_facade_does_not_construct_concrete_components_or_backends() -> None:
    assert _concrete_construction_violations(FACADE_MODULE) == []
