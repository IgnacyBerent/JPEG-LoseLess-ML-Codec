import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "jpg_compress"

REGISTRY_MODULE = SRC / "predictors" / "registry.py"
LOCO_I_MODULE = SRC / "predictors" / "loco_i.py"
BASE_MODULE = SRC / "predictors" / "base.py"

EXPECTED_STABLE_IDS = {
    "LOCO_I_ID": "loco_i",
    "LINEAR_ID": "linear",
    "GBDT_ID": "gbdt",
    "MASKED_CNN_ID": "masked_cnn",
}

ADR_REQUIREMENTS = {
    "fixedpoint": (
        SRC / "utils" / "fixedpoint.py",
        ("C-ADR-0001", "C-ADR-0004", "P-ADR-0001", "P-ADR-0006"),
    ),
    "base": (
        BASE_MODULE,
        ("C-ADR-0001", "C-ADR-0004", "P-ADR-0005", "P-ADR-0006"),
    ),
    "registry": (
        REGISTRY_MODULE,
        ("C-ADR-0001", "P-ADR-0001", "P-ADR-0005", "P-ADR-0006"),
    ),
}

DIRECTION_REQUIREMENTS = {
    "fixedpoint": (
        SRC / "utils" / "fixedpoint.py",
        frozenset({"predictors", "entropy", "codecs", "cli", "benchmark"}),
    ),
    "base": (
        BASE_MODULE,
        frozenset({"entropy", "codecs", "cli", "benchmark"}),
    ),
    "registry": (
        REGISTRY_MODULE,
        frozenset({"entropy", "codecs", "cli", "benchmark"}),
    ),
}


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


def _class_name_derivation_violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"__name__", "__qualname__"}:
            violations.append(f"{path.name}:{node.lineno}: attribute {node.attr}")
        elif isinstance(node, ast.Constant) and node.value in {"__name__", "__qualname__"}:
            violations.append(f"{path.name}:{node.lineno}: string {node.value!r}")
    return violations


@pytest.mark.static
def test_registry_stable_ids_are_module_level_final_wire_constants() -> None:
    assignments = _module_final_assignments(REGISTRY_MODULE)

    for name, expected_value in EXPECTED_STABLE_IDS.items():
        assert name in assignments, f"{name} must be a module-level Final constant"
        value = assignments[name].value
        assert isinstance(value, ast.Constant)
        assert value.value == expected_value


@pytest.mark.static
def test_loco_i_predictor_id_is_final_wire_constant() -> None:
    assignments = _module_final_assignments(LOCO_I_MODULE)

    assert "PREDICTOR_ID" in assignments
    value = assignments["PREDICTOR_ID"].value
    assert value is not None
    if isinstance(value, ast.Name):
        assert value.id == "LOCO_I_ID"
    else:
        assert isinstance(value, ast.Constant)
        assert value.value == "loco_i"


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    ["base", "registry", "loco_i"],
    ids=["base", "registry", "loco_i"],
)
def test_stable_predictor_ids_are_not_derived_from_class_names(module_name: str) -> None:
    paths = {
        "base": BASE_MODULE,
        "registry": REGISTRY_MODULE,
        "loco_i": LOCO_I_MODULE,
    }

    assert _class_name_derivation_violations(paths[module_name]) == []


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(ADR_REQUIREMENTS),
    ids=list(ADR_REQUIREMENTS),
)
def test_contract_modules_cite_governing_adrs(module_name: str) -> None:
    path, required_adrs = ADR_REQUIREMENTS[module_name]
    assert path.is_file()
    tree = ast.parse(path.read_text(encoding="utf-8"))

    docstring = ast.get_docstring(tree)

    assert docstring is not None
    for adr_id in required_adrs:
        assert adr_id in docstring


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(DIRECTION_REQUIREMENTS),
    ids=list(DIRECTION_REQUIREMENTS),
)
def test_contract_modules_respect_package_direction(module_name: str) -> None:
    path, forbidden_roots = DIRECTION_REQUIREMENTS[module_name]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = _imported_modules(tree)

    forbidden = sorted(
        module
        for module in imports
        if module.startswith("jpg_compress.") and module.split(".")[1] in forbidden_roots
    )

    assert forbidden == []
