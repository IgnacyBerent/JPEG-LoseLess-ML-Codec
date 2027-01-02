"""Static architecture, boundary, stable-ID, ADR and harness guardrails."""

import ast
import tomllib
from pathlib import Path

import pytest

from tests.static._ast_helpers import (
    ROOT,
    SRC,
    imported_layer,
    imported_modules,
    imported_names_from,
    module_defined_functions,
    module_final_assignments,
    parse_module,
)

COMPOSITION_MODULE = SRC / "cli" / "composition.py"
CODEC_MODULE = SRC / "codecs" / "codec.py"

LAYER_FORBIDDEN = {
    "predictors": frozenset({"entropy", "codecs", "cli", "benchmark"}),
    "entropy": frozenset({"predictors", "codecs", "cli", "benchmark"}),
    "format": frozenset({"predictors", "entropy", "codecs", "cli", "benchmark"}),
    "utils": frozenset({"predictors", "entropy", "format", "codecs", "cli", "benchmark"}),
    "codecs": frozenset({"cli"}),
}

IO_FORBIDDEN_IMPORTS = frozenset(
    {
        "io",
        "os",
        "pathlib",
        "pickle",
        "shutil",
        "socket",
        "subprocess",
        "tempfile",
        "torch",
        "joblib",
        "urllib",
        "http",
        "requests",
    }
)
IO_FORBIDDEN_CALL_NAMES = frozenset({"open"})
IO_FORBIDDEN_CALL_ATTRS = frozenset(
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
FORMAT_FORBIDDEN_IMPORTS = IO_FORBIDDEN_IMPORTS - {"pathlib"}
FORMAT_FORBIDDEN_CALL_ATTRS = IO_FORBIDDEN_CALL_ATTRS - {"read_bytes", "write_bytes"}
MODEL_ARTIFACT_BUNDLE_MODULE = SRC / "format" / "artifacts.py"
FORMAT_IO_EXEMPT_MODULES = frozenset({MODEL_ARTIFACT_BUNDLE_MODULE})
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

CAUSAL_HELPERS = frozenset(
    {
        "extract_causal_sample",
        "extract_causal_neighborhood",
        "extract_causal_plane",
        "iter_traversal",
        "iter_channel_traversal",
    }
)
CONCRETE_COMPONENT_NAMES = frozenset({"Codec", "ContextModel", "EntropyCoderFacade"})

STABLE_FINAL_IDS = {
    SRC / "entropy" / "mappers.py": {
        "ZIGZAG_MAPPER_ID": "zigzag",
        "HYBRID_TOKEN_MAPPER_ID": "hybrid_token",
    },
    SRC / "entropy" / "golomb_rice.py": {
        "GOLOMB_RICE_BACKEND_ID": "golomb_rice",
        "GOLOMB_RICE_MAPPER_ID": "zigzag",
    },
    SRC / "entropy" / "range_coder.py": {
        "RANGE_BACKEND_ID": "range",
        "RANGE_MAPPER_ID": "hybrid_token",
    },
    SRC / "entropy" / "rans.py": {
        "RANS_BACKEND_ID": "rans",
        "RANS_MAPPER_ID": "hybrid_token",
    },
    SRC / "entropy" / "context.py": {"CONTEXT_MODEL_ID": "shared_causal"},
    SRC / "predictors" / "registry.py": {
        "LOCO_I_ID": "loco_i",
        "LINEAR_ID": "linear",
        "GBDT_ID": "gbdt",
        "MASKED_CNN_ID": "masked_cnn",
    },
}
CLASS_NAME_ID_MODULES = (
    SRC / "predictors" / "base.py",
    SRC / "predictors" / "registry.py",
    SRC / "predictors" / "loco_i.py",
)

LIFECYCLE_ADRS = (
    "C-ADR-0001",
    "C-ADR-0002",
    "C-ADR-0003",
    "C-ADR-0004",
    "C-ADR-0006",
    "C-ADR-0008",
    "E-ADR-0001",
    "E-ADR-0004",
    "P-ADR-0001",
    "P-ADR-0005",
)
GOVERNING_ADRS = tuple(adr for adr in LIFECYCLE_ADRS if adr != "C-ADR-0008")
ADR_GROUPS: dict[str, dict[Path, tuple[str, ...]]] = {
    "container-cli": {
        SRC / "codecs" / "codec.py": LIFECYCLE_ADRS,
        SRC / "cli" / "composition.py": LIFECYCLE_ADRS,
        SRC / "cli" / "application.py": ("C-ADR-0001", "C-ADR-0003", "C-ADR-0008"),
        SRC / "utils" / "images.py": GOVERNING_ADRS,
        SRC / "codecs" / "own.py": LIFECYCLE_ADRS,
    },
    "entropy": {
        SRC / "entropy" / "base.py": ("E-ADR-0001", "E-ADR-0004", "E-ADR-0005"),
        SRC / "entropy" / "mappers.py": ("C-ADR-0004", "E-ADR-0001", "E-ADR-0004"),
        SRC / "entropy" / "context.py": (
            "C-ADR-0002",
            "C-ADR-0004",
            "E-ADR-0001",
            "E-ADR-0004",
        ),
        SRC / "entropy" / "golomb_rice.py": ("E-ADR-0001", "E-ADR-0004", "E-ADR-0005"),
        SRC / "entropy" / "range_coder.py": (
            "C-ADR-0004",
            "C-ADR-0007",
            "E-ADR-0001",
            "E-ADR-0003",
            "E-ADR-0004",
        ),
        SRC / "entropy" / "rans.py": (
            "C-ADR-0005",
            "E-ADR-0001",
            "E-ADR-0002",
            "E-ADR-0004",
        ),
        SRC / "entropy" / "facade.py": (
            "C-ADR-0001",
            "C-ADR-0003",
            "C-ADR-0004",
            "E-ADR-0001",
            "E-ADR-0004",
            "E-ADR-0005",
        ),
    },
    "predictors": {
        SRC / "utils" / "fixedpoint.py": (
            "C-ADR-0001",
            "C-ADR-0004",
            "P-ADR-0001",
            "P-ADR-0006",
        ),
        SRC / "predictors" / "base.py": (
            "C-ADR-0001",
            "C-ADR-0004",
            "P-ADR-0005",
            "P-ADR-0006",
        ),
        SRC / "predictors" / "registry.py": (
            "C-ADR-0001",
            "P-ADR-0001",
            "P-ADR-0005",
            "P-ADR-0006",
        ),
        SRC / "predictors" / "loco_i.py": (
            "C-ADR-0002",
            "C-ADR-0004",
            "P-ADR-0001",
            "P-ADR-0006",
        ),
        SRC / "predictors" / "features.py": (
            "C-ADR-0002",
            "C-ADR-0004",
            "P-ADR-0001",
            "P-ADR-0006",
        ),
    },
    "format": dict.fromkeys(
        sorted((SRC / "format").glob("*.py")),
        ("C-ADR-0003", "C-ADR-0004", "C-ADR-0006"),
    ),
    "pixels": {
        SRC / "utils" / "pixels.py": ("C-ADR-0002", "C-ADR-0004"),
    },
}


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_concrete_component_name(name: str) -> bool:
    return name in CONCRETE_COMPONENT_NAMES or name.endswith(("Predictor", "Backend", "Mapper"))


class _ConstructionVisitor(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self._path = path
        self._function_stack: list[str] = []
        self.violations: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._function_stack.append(node.name)
        self.generic_visit(node)
        self._function_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        if (
            name is not None
            and _is_concrete_component_name(name)
            and not self._is_allowed_predictor_factory()
        ):
            relative = self._path.relative_to(SRC).as_posix()
            self.violations.append(f"{relative}:{node.lineno}: constructs concrete {name}")
        self.generic_visit(node)

    def _is_allowed_predictor_factory(self) -> bool:
        if self._path.parent != SRC / "predictors" or not self._function_stack:
            return False
        function_name = self._function_stack[-1]
        return function_name.startswith("create_") and function_name.endswith("_predictor")


def _io_violations(
    path: Path,
    *,
    forbidden_imports: frozenset[str],
    forbidden_call_attrs: frozenset[str],
) -> list[str]:
    tree = parse_module(path)
    relative = path.relative_to(SRC).as_posix()
    violations = [
        f"{relative}: imports {module}"
        for module in sorted(imported_modules(tree))
        if module.split(".")[0] in forbidden_imports
    ]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in IO_FORBIDDEN_CALL_NAMES:
            violations.append(f"{relative}:{node.lineno}: calls {func.id}")
        elif isinstance(func, ast.Attribute) and func.attr in forbidden_call_attrs:
            violations.append(f"{relative}:{node.lineno}: calls .{func.attr}")
    return violations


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


@pytest.mark.static
@pytest.mark.parametrize("layer", list(LAYER_FORBIDDEN), ids=list(LAYER_FORBIDDEN))
def test_package_direction_graph_respects_layer_contracts_passes(layer: str) -> None:
    forbidden_roots = LAYER_FORBIDDEN[layer]
    violations: list[str] = []
    for path in sorted((SRC / layer).rglob("*.py")):
        tree = parse_module(path)
        relative = path.relative_to(SRC).as_posix()
        for module in sorted(imported_modules(tree)):
            imported = imported_layer(module)
            if imported is not None and imported in forbidden_roots:
                violations.append(f"{relative}: imports {module}")

    assert violations == []


@pytest.mark.static
def test_range_backend_imports_only_pure_symbol_coding_dependencies_passes() -> None:
    path = SRC / "entropy" / "range_coder.py"
    assert path.is_file()
    forbidden_prefixes = (
        "numpy",
        "jpg_compress.predictors",
        "jpg_compress.codecs",
        "jpg_compress.cli",
        "jpg_compress.benchmark",
        "jpg_compress.utils.pixels",
        "jpg_compress.entropy.context",
        "jpg_compress.entropy.mappers",
    )
    violations = sorted(
        module
        for module in imported_modules(parse_module(path))
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    )

    assert violations == []


@pytest.mark.static
def test_rans_backend_imports_only_pure_symbol_coding_dependencies_passes() -> None:
    path = SRC / "entropy" / "rans.py"
    assert path.is_file()
    forbidden_prefixes = (
        "numpy",
        "jpg_compress.predictors",
        "jpg_compress.codecs",
        "jpg_compress.cli",
        "jpg_compress.benchmark",
        "jpg_compress.utils.pixels",
        "jpg_compress.entropy.context",
        "jpg_compress.entropy.mappers",
    )
    violations = sorted(
        module
        for module in imported_modules(parse_module(path))
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    )

    assert violations == []


@pytest.mark.static
def test_codec_loop_depends_only_on_injected_interfaces_and_utils_passes() -> None:
    package_imports = sorted(
        module
        for module in imported_modules(parse_module(CODEC_MODULE))
        if module.startswith("jpg_compress.")
    )
    allowed = {"jpg_compress.entropy.base", "jpg_compress.predictors.base"}
    unexpected = [
        module
        for module in package_imports
        if module not in allowed and not module.startswith("jpg_compress.utils.")
    ]

    assert unexpected == []


@pytest.mark.static
def test_pure_processing_modules_contain_no_float_computation_passes() -> None:
    modules = [
        *sorted((SRC / "predictors").rglob("*.py")),
        *sorted((SRC / "entropy").rglob("*.py")),
    ]
    violations = [violation for path in modules for violation in _float_violations(path)]

    assert violations == []


@pytest.mark.static
def test_processing_modules_perform_no_filesystem_model_or_process_io_passes() -> None:
    processing_modules = [
        CODEC_MODULE,
        *sorted((SRC / "predictors").rglob("*.py")),
        *sorted((SRC / "entropy").rglob("*.py")),
    ]
    violations = [
        violation
        for path in processing_modules
        for violation in _io_violations(
            path,
            forbidden_imports=IO_FORBIDDEN_IMPORTS,
            forbidden_call_attrs=IO_FORBIDDEN_CALL_ATTRS,
        )
    ]

    assert violations == []


@pytest.mark.static
def test_format_io_is_forbidden_except_in_bundle_artifacts_boundary_module_passes() -> None:
    """All format modules stay I/O-free except the approved model-bundle boundary.

    `format/artifacts.py` is the explicit model artifact bundle validation,
    serialization and loader boundary per coding standard rule 5; every other
    format module remains subject to the full format I/O scan.
    """
    format_modules = sorted((SRC / "format").rglob("*.py"))
    assert MODEL_ARTIFACT_BUNDLE_MODULE in format_modules
    assert frozenset({MODEL_ARTIFACT_BUNDLE_MODULE}) == FORMAT_IO_EXEMPT_MODULES
    guarded_modules = [path for path in format_modules if path not in FORMAT_IO_EXEMPT_MODULES]
    violations = [
        violation
        for path in guarded_modules
        for violation in _io_violations(
            path,
            forbidden_imports=FORMAT_FORBIDDEN_IMPORTS,
            forbidden_call_attrs=FORMAT_FORBIDDEN_CALL_ATTRS,
        )
    ]

    assert violations == []


@pytest.mark.static
def test_only_composition_root_constructs_concrete_components_passes() -> None:
    assert COMPOSITION_MODULE.is_file()
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if path == COMPOSITION_MODULE:
            continue
        visitor = _ConstructionVisitor(path)
        visitor.visit(parse_module(path))
        violations.extend(visitor.violations)

    assert violations == []


@pytest.mark.static
def test_shared_causal_helpers_live_only_in_utils_and_context_imports_them_passes() -> None:
    pixels_module = SRC / "utils" / "pixels.py"
    assert pixels_module.is_file()
    assert module_defined_functions(pixels_module) >= CAUSAL_HELPERS

    duplicated = {
        path.relative_to(SRC).as_posix(): sorted(CAUSAL_HELPERS & module_defined_functions(path))
        for path in SRC.rglob("*.py")
        if not path.relative_to(SRC).as_posix().startswith("utils/")
        and CAUSAL_HELPERS & module_defined_functions(path)
    }
    assert duplicated == {}

    context_tree = parse_module(SRC / "entropy" / "context.py")
    assert imported_names_from(context_tree, "jpg_compress.utils.pixels") >= {
        "extract_causal_quad",
        "extract_causal_plane",
    }


@pytest.mark.static
def test_stable_wire_ids_are_final_constants_and_not_derived_from_class_names_passes() -> None:
    for path, expected_ids in STABLE_FINAL_IDS.items():
        assignments = module_final_assignments(path)
        for name, expected_value in expected_ids.items():
            assert name in assignments, f"{name} must be a module-level Final constant"
            value = assignments[name].value
            assert isinstance(value, ast.Constant)
            assert value.value == expected_value

    loco_assignments = module_final_assignments(SRC / "predictors" / "loco_i.py")
    assert "PREDICTOR_ID" in loco_assignments
    loco_value = loco_assignments["PREDICTOR_ID"].value
    if isinstance(loco_value, ast.Name):
        assert loco_value.id == "LOCO_I_ID"
    else:
        assert isinstance(loco_value, ast.Constant)
        assert loco_value.value == "loco_i"

    for path in CLASS_NAME_ID_MODULES:
        tree = parse_module(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"__name__", "__qualname__"}:
                raise AssertionError(f"{path.name}:{node.lineno}: attribute {node.attr}")
            if isinstance(node, ast.Constant) and node.value in {"__name__", "__qualname__"}:
                raise AssertionError(f"{path.name}:{node.lineno}: string {node.value!r}")


@pytest.mark.static
@pytest.mark.parametrize("group", list(ADR_GROUPS), ids=list(ADR_GROUPS))
def test_governing_adrs_are_cited_in_module_docstrings_passes(group: str) -> None:
    for path, required_adrs in ADR_GROUPS[group].items():
        assert path.is_file()
        docstring = ast.get_docstring(parse_module(path))
        assert docstring is not None, f"{path} is missing a module docstring"
        for adr_id in required_adrs:
            assert adr_id in docstring, f"{path} docstring must cite {adr_id}"


@pytest.mark.static
def test_pytest_config_registers_tiers_and_strict_options_passes() -> None:
    ini_options = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"][
        "pytest"
    ]["ini_options"]
    markers = {}
    for marker in ini_options["markers"]:
        name, description = marker.split(":", 1)
        markers[name.strip()] = description.strip()

    assert markers["static"]
    assert markers["integration"]
    addopts = ini_options["addopts"].split()
    assert {"--strict-markers", "--strict-config", "--random"} <= set(addopts)
    assert ini_options["testpaths"] == ["tests"]
