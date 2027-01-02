import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pytest_mock import MockerFixture

from jpg_compress.training import masked_cnn as training_masked_cnn
from jpg_compress.training.__main__ import (
    COMBINED_METHODS,
    SUPPORTED_METHODS,
    TRAINABLE_METHODS,
    build_parser,
    main,
)
from jpg_compress.training.masked_cnn import MISSING_TORCH_MESSAGE


def _fake_pipeline_module(
    module_name: str,
    function_name: str,
    captured: dict[str, Any],
    *,
    result: SimpleNamespace | None = None,
    error: Exception | None = None,
    on_call: Callable[[], None] | None = None,
) -> types.ModuleType:
    module = types.ModuleType(module_name)

    def run_pipeline(**kwargs: Any) -> SimpleNamespace:
        if on_call is not None:
            on_call()
        captured.update(kwargs)
        if error is not None:
            raise error
        assert result is not None
        return result

    setattr(module, function_name, run_pipeline)
    return module


def _training_result(
    tmp_path: Path,
    method: str,
    selected_configuration: dict[str, object],
    *,
    entropy: float = 1.25,
    mae: float = 2.5,
) -> SimpleNamespace:
    return SimpleNamespace(
        selected_config=SimpleNamespace(as_metadata=lambda: selected_configuration),
        validation_metrics=SimpleNamespace(entropy=entropy, mae=mae),
        bundle_dir=tmp_path / "models" / method / "v2",
        metadata=SimpleNamespace(bundle_hash=method[0] * 64),
    )


def _missing_torch(name: str) -> Any:
    raise ModuleNotFoundError("No module named 'torch'", name=name)


def _record_order(order: list[str], label: str) -> Callable[[], None]:
    def _record() -> None:
        order.append(label)

    return _record


def test_training_parser_defaults_aliases_and_supported_methods_pass() -> None:
    parser = build_parser()

    defaults = parser.parse_args([])
    provided = parser.parse_args(
        [
            "--method",
            "linear",
            "--model-version",
            "v2",
            "--dataset-dir",
            "custom-dataset",
            "--models-root",
            "custom-models",
        ]
    )

    assert TRAINABLE_METHODS == SUPPORTED_METHODS == ("linear", "gbdt", "masked_cnn")
    assert COMBINED_METHODS == ("all", "combined")
    assert defaults.method == "linear"
    assert defaults.version == "v1"
    assert defaults.models_root == Path("models")
    assert defaults.dataset == Path("dataset")
    assert provided.method == "linear"
    assert provided.version == "v2"
    assert provided.dataset == Path("custom-dataset")
    assert provided.models_root == Path("custom-models")


@pytest.mark.parametrize(
    ("method", "module_name", "function_name", "configuration"),
    [
        (
            "linear",
            "jpg_compress.training.linear_pipeline",
            "run_linear_training",
            {"context_construction": "kmeans", "context_count": 8},
        ),
        (
            "gbdt",
            "jpg_compress.training.gbdt_pipeline",
            "run_gbdt_training",
            {"loss": "squared_error", "learning_rate": 0.1},
        ),
    ],
    ids=["linear", "gbdt"],
)
def test_training_main_forwards_non_torch_methods_and_prints_summary_passes(
    mocker: MockerFixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    method: str,
    module_name: str,
    function_name: str,
    configuration: dict[str, object],
) -> None:
    result = _training_result(tmp_path, method, configuration)
    captured: dict[str, Any] = {}
    fake_module = _fake_pipeline_module(module_name, function_name, captured, result=result)
    mocker.patch.dict(sys.modules, {module_name: fake_module})
    mocker.patch.object(
        training_masked_cnn,
        "import_module",
        side_effect=AssertionError("torch must not be imported"),
    )
    dataset_dir = tmp_path / "dataset"
    models_root = tmp_path / "models"

    code = main(
        [
            "--method",
            method,
            "--dataset",
            str(dataset_dir),
            "--models-root",
            str(models_root),
            "--version",
            "v2",
        ]
    )

    assert code == 0
    assert captured["dataset_dir"] == dataset_dir
    assert captured["models_root"] == models_root
    assert captured["version"] == "v2"
    progress = captured["progress"]
    assert callable(progress)
    progress("progress-line")
    captured_io = capsys.readouterr()
    assert "Training summary:" in captured_io.out
    assert f"  method: {method}" in captured_io.out
    assert f"  selected_configuration: {configuration}" in captured_io.out
    assert "  validation_entropy: 1.250000 bits/subpixel" in captured_io.out
    assert "  validation_mae: 2.500000" in captured_io.out
    assert f"  bundle_dir: {result.bundle_dir}" in captured_io.out
    assert f"  bundle_hash: {method[0] * 64}" in captured_io.out
    assert "progress-line" in captured_io.out
    assert "uv sync --group models" not in captured_io.out
    assert captured_io.err == ""


def test_training_main_masked_cnn_checks_torch_then_forwards_and_prints_summary_passes(
    mocker: MockerFixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = _training_result(
        tmp_path,
        "masked_cnn",
        {"layers": 2, "hidden_channels": 32},
        entropy=0.5,
        mae=1.0,
    )
    captured: dict[str, Any] = {}
    order: list[str] = []
    fake_module = _fake_pipeline_module(
        "jpg_compress.training.masked_cnn_pipeline",
        "run_masked_cnn_training",
        captured,
        result=result,
        on_call=lambda: order.append("run"),
    )
    mocker.patch.dict(
        sys.modules,
        {"jpg_compress.training.masked_cnn_pipeline": fake_module},
    )
    require_mock = mocker.patch.object(
        training_masked_cnn,
        "require_torch",
        side_effect=_record_order(order, "require_torch"),
    )
    dataset_dir = tmp_path / "dataset"
    models_root = tmp_path / "models"

    code = main(
        [
            "--method",
            "masked_cnn",
            "--dataset",
            str(dataset_dir),
            "--models-root",
            str(models_root),
            "--version",
            "v2",
        ]
    )

    assert code == 0
    assert order == ["require_torch", "run"]
    require_mock.assert_called_once_with()
    assert captured["dataset_dir"] == dataset_dir
    assert captured["models_root"] == models_root
    assert captured["version"] == "v2"
    output = capsys.readouterr().out
    assert "  method: masked_cnn" in output
    assert "  selected_configuration: {'layers': 2, 'hidden_channels': 32}" in output
    assert f"  bundle_hash: {'m' * 64}" in output


@pytest.mark.parametrize("alias", ["all", "combined"], ids=["all", "combined"])
def test_training_main_combined_alias_runs_all_methods_in_order_and_prints_summaries_passes(
    mocker: MockerFixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    alias: str,
) -> None:
    order: list[str] = []
    results = {
        "linear": _training_result(tmp_path, "linear", {"method": "linear"}),
        "gbdt": _training_result(tmp_path, "gbdt", {"method": "gbdt"}),
        "masked_cnn": _training_result(tmp_path, "masked_cnn", {"method": "masked_cnn"}),
    }
    captured_modules: dict[str, dict[str, Any]] = {}
    fake_modules: dict[str, types.ModuleType] = {}
    method_specs = [
        ("linear", "jpg_compress.training.linear_pipeline", "run_linear_training"),
        ("gbdt", "jpg_compress.training.gbdt_pipeline", "run_gbdt_training"),
        ("masked_cnn", "jpg_compress.training.masked_cnn_pipeline", "run_masked_cnn_training"),
    ]
    for method, module_name, function_name in method_specs:
        captured_modules[method] = {}
        fake_modules[module_name] = _fake_pipeline_module(
            module_name,
            function_name,
            captured_modules[method],
            result=results[method],
            on_call=_record_order(order, method),
        )
    mocker.patch.dict(sys.modules, fake_modules)
    require_mock = mocker.patch.object(
        training_masked_cnn,
        "require_torch",
        side_effect=_record_order(order, "require_torch"),
    )

    code = main(["--method", alias, "--version", "v2"])

    assert code == 0
    assert order == ["require_torch", "linear", "gbdt", "masked_cnn"]
    require_mock.assert_called_once_with()
    for method, _, _ in method_specs:
        assert captured_modules[method]["version"] == "v2"
        assert captured_modules[method]["dataset_dir"] == Path("dataset")
        assert captured_modules[method]["models_root"] == Path("models")
    output = capsys.readouterr().out
    assert "Training summary:" in output
    for method in ("linear", "gbdt", "masked_cnn"):
        assert f"  method: {method}" in output
        assert f"  bundle_hash: {method[0] * 64}" in output


def test_training_main_reports_training_failure_and_returns_one_fails(
    mocker: MockerFixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}
    fake_module = _fake_pipeline_module(
        "jpg_compress.training.linear_pipeline",
        "run_linear_training",
        captured,
        error=ValueError("bad dataset"),
    )
    mocker.patch.dict(sys.modules, {"jpg_compress.training.linear_pipeline": fake_module})

    code = main(
        [
            "--method",
            "linear",
            "--dataset",
            str(tmp_path / "dataset"),
            "--models-root",
            str(tmp_path / "models"),
        ]
    )

    assert code == 1
    assert "Training failed: bad dataset" in capsys.readouterr().err


@pytest.mark.parametrize(
    "method", ["masked_cnn", "all", "combined"], ids=["masked-cnn", "all", "combined"]
)
def test_training_main_reports_missing_torch_with_models_group_hint_fails(
    mocker: MockerFixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    captured: dict[str, Any] = {}
    fake_module = _fake_pipeline_module(
        "jpg_compress.training.masked_cnn_pipeline",
        "run_masked_cnn_training",
        captured,
    )
    mocker.patch.dict(
        sys.modules,
        {"jpg_compress.training.masked_cnn_pipeline": fake_module},
    )
    monkeypatch.setattr(training_masked_cnn, "import_module", _missing_torch)

    code = main(
        [
            "--method",
            method,
            "--dataset",
            str(tmp_path / "dataset"),
            "--models-root",
            str(tmp_path / "models"),
        ]
    )

    assert code == 1
    captured_io = capsys.readouterr()
    assert "Training failed:" in captured_io.err
    assert MISSING_TORCH_MESSAGE in captured_io.err
    assert "uv sync --group models" in captured_io.err
    assert "Training summary:" not in captured_io.out
    assert captured == {}


@pytest.mark.parametrize(
    ("method", "fragment"),
    [
        ("loco_i", "Unsupported method 'loco_i'"),
        ("bogus", "Unsupported method 'bogus'"),
    ],
    ids=["loco-i", "unknown"],
)
def test_training_main_rejects_unsupported_methods_without_loading_training_fails(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    method: str,
    fragment: str,
) -> None:
    mocker.patch.dict(
        sys.modules,
        {
            "jpg_compress.training.linear_pipeline": None,
            "jpg_compress.training.gbdt_pipeline": None,
            "jpg_compress.training.masked_cnn_pipeline": None,
        },
    )

    with pytest.raises(SystemExit) as exc_info:
        main(["--method", method])

    assert exc_info.value.code == 2
    error_output = capsys.readouterr().err
    assert fragment in error_output
    assert "linear, gbdt, masked_cnn" in error_output
    assert "all, combined" in error_output


def test_training_module_help_succeeds_without_loading_training_or_torch_passes() -> None:
    script = (
        "import contextlib\n"
        "import io\n"
        "import runpy\n"
        "import sys\n"
        "buffer = io.StringIO()\n"
        "sys.argv = ['jpg_compress.training', '--help']\n"
        "code = None\n"
        "with contextlib.redirect_stdout(buffer):\n"
        "    try:\n"
        "        runpy.run_module('jpg_compress.training', run_name='__main__')\n"
        "    except SystemExit as exc:\n"
        "        code = exc.code\n"
        "help_text = buffer.getvalue()\n"
        "options = ('--method', '--version', '--models-root', '--dataset')\n"
        "methods = ('linear', 'gbdt', 'masked_cnn')\n"
        "help_ok = all(option in help_text for option in options)\n"
        "help_ok = help_ok and all(method in help_text for method in methods)\n"
        "help_ok = help_ok and 'uv sync --group models' not in help_text\n"
        "print('CODE', code)\n"
        "print('HELP', help_ok)\n"
        "loaded = [\n"
        "    name\n"
        "    for name in (\n"
        "        'torch',\n"
        "        'sklearn',\n"
        "        'jpg_compress.training.linear_pipeline',\n"
        "        'jpg_compress.training.linear',\n"
        "        'jpg_compress.training.gbdt_pipeline',\n"
        "        'jpg_compress.training.gbdt',\n"
        "        'jpg_compress.training.masked_cnn_pipeline',\n"
        "        'jpg_compress.training.masked_cnn',\n"
        "        'jpg_compress.training.pipeline',\n"
        "        'jpg_compress.training.metrics',\n"
        "        'jpg_compress.training.split',\n"
        "        'jpg_compress.training.dataset',\n"
        "    )\n"
        "    if name in sys.modules\n"
        "]\n"
        "print('LOADED', ','.join(loaded))\n"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["CODE 0", "HELP True", "LOADED "]
