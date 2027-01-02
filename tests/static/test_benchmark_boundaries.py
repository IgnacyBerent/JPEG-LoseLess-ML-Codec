"""Static boundary, composition, ADR and size-accounting checks for the benchmark."""

import ast
from pathlib import Path
from typing import Final

import pytest

from tests.static._ast_helpers import SRC, imported_modules, imported_names_from, parse_module

BENCHMARK_MODULE: Final = SRC / "cli" / "benchmark.py"
OWN_CODEC_MODULE: Final = SRC / "codecs" / "own.py"
CODEC_REGISTRY_MODULE: Final = SRC / "codecs" / "__init__.py"
BENCHMARK_GOVERNING_ADRS: Final = (
    "C-ADR-0001",
    "C-ADR-0005",
    "C-ADR-0006",
    "E-ADR-0001",
    "P-ADR-0001",
    "P-ADR-0005",
)
CONCRETE_COMPONENT_NAMES: Final = frozenset({"Codec", "ContextModel", "EntropyCoderFacade"})


def _print_call_lines(path: Path) -> list[int]:
    tree = parse_module(path)
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


@pytest.mark.static
def test_benchmark_docstring_cites_governing_adrs_and_contract_conventions_passes() -> None:
    docstring = ast.get_docstring(parse_module(BENCHMARK_MODULE))
    assert docstring is not None
    for adr_id in BENCHMARK_GOVERNING_ADRS:
        assert adr_id in docstring, f"benchmark.py docstring must cite {adr_id}"
    assert "Own/<predictor>/<entropy>" in docstring
    assert "never payload-only" in docstring
    assert "model_artifact_bytes" in docstring
    assert "decode_time_s" in docstring
    assert "blank/NA" in docstring


@pytest.mark.static
def test_benchmark_and_related_module_docstrings_cite_governing_adrs_passes() -> None:
    registry_docstring = ast.get_docstring(parse_module(CODEC_REGISTRY_MODULE))
    assert registry_docstring is not None
    for adr_id in ("C-ADR-0001", "C-ADR-0005", "E-ADR-0001", "P-ADR-0001", "P-ADR-0005"):
        assert adr_id in registry_docstring, f"codecs/__init__.py must cite {adr_id}"
    own_docstring = ast.get_docstring(parse_module(OWN_CODEC_MODULE))
    assert own_docstring is not None
    for adr_id in ("C-ADR-0001", "C-ADR-0006", "E-ADR-0001", "P-ADR-0001", "P-ADR-0005"):
        assert adr_id in own_docstring, f"codecs/own.py must cite {adr_id}"


@pytest.mark.static
def test_benchmark_print_boundary_stays_in_benchmark_entry_module_passes() -> None:
    assert _print_call_lines(BENCHMARK_MODULE) != []
    assert _print_call_lines(OWN_CODEC_MODULE) == []
    assert _print_call_lines(CODEC_REGISTRY_MODULE) == []


@pytest.mark.static
def test_benchmark_uses_composition_root_without_concrete_construction_passes() -> None:
    tree = parse_module(BENCHMARK_MODULE)
    imported_names = imported_names_from(tree, "jpg_compress.cli.composition")
    assert {"CompositionSession", "SelectionKey", "write_encoded_image"} <= imported_names

    forbidden_prefixes = (
        "jpg_compress.predictors",
        "jpg_compress.entropy",
        "jpg_compress.training",
    )
    violations = sorted(
        module
        for module in imported_modules(tree)
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    )
    assert violations == []

    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    concrete_calls: list[str] = []
    for node in calls:
        name = _call_name(node.func)
        if name is None:
            continue
        if name in CONCRETE_COMPONENT_NAMES or name.endswith(("Predictor", "Backend", "Mapper")):
            concrete_calls.append(f"line {node.lineno}: {name}")
    assert concrete_calls == []
    assert any(
        isinstance(node.func, ast.Name) and node.func.id == "CompositionSession" for node in calls
    )
    assert any(
        isinstance(node.func, ast.Attribute) and node.func.attr == "prepare" for node in calls
    )


@pytest.mark.static
def test_benchmark_size_accounting_uses_full_output_file_not_payload_passes() -> None:
    tree = parse_module(BENCHMARK_MODULE)
    nodes = list(ast.walk(tree))
    payload_length_violations = [
        f"line {node.lineno}: len(payload)"
        for node in nodes
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and any(
            (isinstance(argument, ast.Name) and argument.id == "payload")
            or (isinstance(argument, ast.Attribute) and argument.attr == "payload")
            for argument in node.args
        )
    ]
    payload_length_violations.extend(
        f"line {node.lineno}: payload_length"
        for node in nodes
        if isinstance(node, ast.Attribute) and node.attr == "payload_length"
    )
    assert payload_length_violations == []

    row_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_benchmark_row"
    ]
    assert len(row_calls) == 2
    for call in row_calls:
        size_keyword = next(keyword for keyword in call.keywords if keyword.arg == "size_bytes")
        value = size_keyword.value
        assert isinstance(value, ast.Attribute)
        assert value.attr == "st_size"
        assert isinstance(value.value, ast.Call)
        assert isinstance(value.value.func, ast.Attribute)
        assert value.value.func.attr == "stat"
