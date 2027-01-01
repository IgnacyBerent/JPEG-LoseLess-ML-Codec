import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "jpg_compress"
COMPOSITION_MODULE = SRC / "cli" / "composition.py"
APPLICATION_MODULE = SRC / "cli" / "application.py"
CODEC_MODULE = SRC / "codecs" / "codec.py"
OWN_MODULE = SRC / "codecs" / "own.py"
IMAGES_MODULE = SRC / "utils" / "images.py"

GOVERNING_ADRS = (
    "C-ADR-0001",
    "C-ADR-0002",
    "C-ADR-0003",
    "C-ADR-0004",
    "C-ADR-0006",
    "E-ADR-0001",
    "E-ADR-0004",
    "P-ADR-0001",
    "P-ADR-0005",
)
LIFECYCLE_ADRS = (*GOVERNING_ADRS, "C-ADR-0008")
ADR_REQUIREMENTS = {
    "codec": (CODEC_MODULE, LIFECYCLE_ADRS),
    "composition": (COMPOSITION_MODULE, LIFECYCLE_ADRS),
    "application": (APPLICATION_MODULE, ("C-ADR-0001", "C-ADR-0003", "C-ADR-0008")),
    "images": (IMAGES_MODULE, GOVERNING_ADRS),
    "own": (OWN_MODULE, LIFECYCLE_ADRS),
}

LOWER_LAYER_FORBIDDEN = {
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


def _imported_module_names(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
            if node.module == "jpg_compress":
                modules.update(f"jpg_compress.{alias.name}" for alias in node.names)
    return modules


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_concrete_component_name(name: str) -> bool:
    if name in {"Codec", "ContextModel", "EntropyCoderFacade"}:
        return True
    return name.endswith(("Predictor", "Backend", "Mapper"))


class _ConcreteConstructionVisitor(ast.NodeVisitor):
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
            and not self._is_allowed_predictor_factory(name)
        ):
            relative = self._path.relative_to(SRC).as_posix()
            self.violations.append(f"{relative}:{node.lineno}: constructs concrete {name}")
        self.generic_visit(node)

    def _is_allowed_predictor_factory(self, _name: str) -> bool:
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
    tree = ast.parse(path.read_text(encoding="utf-8"))
    relative = path.relative_to(SRC).as_posix()
    violations: list[str] = []
    violations.extend(
        f"{relative}: imports {module}"
        for module in sorted(_imported_module_names(tree))
        if module.split(".")[0] in forbidden_imports
    )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in IO_FORBIDDEN_CALL_NAMES:
            violations.append(f"{relative}:{node.lineno}: calls {func.id}")
        elif isinstance(func, ast.Attribute) and func.attr in forbidden_call_attrs:
            violations.append(f"{relative}:{node.lineno}: calls .{func.attr}")
    return violations


@pytest.mark.static
def test_only_composition_root_constructs_concrete_components_passes() -> None:
    assert COMPOSITION_MODULE.is_file()
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if path == COMPOSITION_MODULE:
            continue
        visitor = _ConcreteConstructionVisitor(path)
        visitor.visit(ast.parse(path.read_text(encoding="utf-8")))
        violations.extend(visitor.violations)

    assert violations == []


@pytest.mark.static
def test_lower_layers_respect_package_direction_passes() -> None:
    violations: list[str] = []
    for layer, forbidden_roots in LOWER_LAYER_FORBIDDEN.items():
        for path in sorted((SRC / layer).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            relative = path.relative_to(SRC).as_posix()
            for module in sorted(_imported_module_names(tree)):
                if not module.startswith("jpg_compress."):
                    continue
                imported_layer = module.split(".")[1]
                if imported_layer in forbidden_roots:
                    violations.append(f"{relative}: imports {module}")

    assert violations == []


@pytest.mark.static
def test_codec_module_depends_only_on_injected_interfaces_and_utils_passes() -> None:
    tree = ast.parse(CODEC_MODULE.read_text(encoding="utf-8"))
    package_imports = sorted(
        module for module in _imported_module_names(tree) if module.startswith("jpg_compress.")
    )
    allowed = {
        "jpg_compress.entropy.base",
        "jpg_compress.predictors.base",
    }
    unexpected = [
        module
        for module in package_imports
        if module not in allowed and not module.startswith("jpg_compress.utils.")
    ]

    assert unexpected == []


@pytest.mark.static
def test_codec_predictors_and_entropy_perform_no_filesystem_model_or_process_io_passes() -> None:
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
def test_format_performs_only_supplied_path_container_io_without_model_or_process_io_passes() -> (
    None
):
    format_modules = sorted((SRC / "format").rglob("*.py"))
    violations = [
        violation
        for path in format_modules
        for violation in _io_violations(
            path,
            forbidden_imports=FORMAT_FORBIDDEN_IMPORTS,
            forbidden_call_attrs=FORMAT_FORBIDDEN_CALL_ATTRS,
        )
    ]

    assert violations == []


@pytest.mark.static
@pytest.mark.parametrize(
    "module_name",
    list(ADR_REQUIREMENTS),
    ids=list(ADR_REQUIREMENTS),
)
def test_codec_composition_and_image_modules_cite_governing_adrs_passes(
    module_name: str,
) -> None:
    path, required_adrs = ADR_REQUIREMENTS[module_name]
    assert path.is_file()
    tree = ast.parse(path.read_text(encoding="utf-8"))

    docstring = ast.get_docstring(tree)

    assert docstring is not None
    for adr_id in required_adrs:
        assert adr_id in docstring
