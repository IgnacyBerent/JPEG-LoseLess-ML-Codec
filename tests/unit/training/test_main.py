import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pytest_mock import MockerFixture

from jpg_compress.training.__main__ import SUPPORTED_METHODS, build_parser, main


def _fake_pipeline_module(
    captured: dict[str, Any],
    *,
    result: SimpleNamespace | None = None,
    error: Exception | None = None,
) -> types.ModuleType:
    module = types.ModuleType("jpg_compress.training.linear_pipeline")

    def run_linear_training(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        if error is not None:
            raise error
        assert result is not None
        return result

    module.run_linear_training = run_linear_training  # type: ignore[attr-defined]
    return module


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

    assert SUPPORTED_METHODS == ("linear",)
    assert defaults.method == "linear"
    assert defaults.version == "v1"
    assert defaults.models_root == Path("models")
    assert defaults.dataset == Path("dataset")
    assert provided.method == "linear"
    assert provided.version == "v2"
    assert provided.dataset == Path("custom-dataset")
    assert provided.models_root == Path("custom-models")


def test_training_main_forwards_linear_options_and_prints_summary_passes(
    mocker: MockerFixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = SimpleNamespace(
        selected_config=SimpleNamespace(
            as_metadata=lambda: {"context_construction": "kmeans", "context_count": 8}
        ),
        validation_metrics=SimpleNamespace(entropy=1.25, mae=2.5),
        bundle_dir=tmp_path / "models" / "linear" / "v2",
        metadata=SimpleNamespace(bundle_hash="a" * 64),
    )
    captured: dict[str, Any] = {}
    fake_module = _fake_pipeline_module(captured, result=result)
    mocker.patch.dict(sys.modules, {"jpg_compress.training.linear_pipeline": fake_module})
    dataset_dir = tmp_path / "dataset"
    models_root = tmp_path / "models"

    code = main(
        [
            "--method",
            "linear",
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
    output = capsys.readouterr().out
    assert "Training summary:" in output
    assert "  method: linear" in output
    assert "  selected_configuration: {'context_construction': 'kmeans', 'context_count': 8}" in (
        output
    )
    assert "  validation_entropy: 1.250000 bits/subpixel" in output
    assert "  validation_mae: 2.500000" in output
    assert f"  bundle_dir: {result.bundle_dir}" in output
    assert f"  bundle_hash: {'a' * 64}" in output
    assert "progress-line" in output


def test_training_main_reports_training_failure_and_returns_one_fails(
    mocker: MockerFixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}
    fake_module = _fake_pipeline_module(captured, error=ValueError("bad dataset"))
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
    ("method", "fragment"),
    [
        ("gbdt", "not yet supported"),
        ("masked_cnn", "not yet supported"),
        ("loco_i", "Unsupported method 'loco_i'"),
        ("bogus", "Unsupported method 'bogus'"),
    ],
    ids=["gbdt", "masked-cnn", "loco-i", "unknown"],
)
def test_training_main_rejects_unsupported_methods_without_loading_training_fails(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    method: str,
    fragment: str,
) -> None:
    mocker.patch.dict(sys.modules, {"jpg_compress.training.linear_pipeline": None})

    with pytest.raises(SystemExit) as exc_info:
        main(["--method", method])

    assert exc_info.value.code == 2
    error_output = capsys.readouterr().err
    assert fragment in error_output
    assert "linear" in error_output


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
        "print('CODE', code)\n"
        "print('HELP', all(option in help_text for option in options))\n"
        "loaded = [\n"
        "    name\n"
        "    for name in (\n"
        "        'torch',\n"
        "        'sklearn',\n"
        "        'jpg_compress.training.linear_pipeline',\n"
        "        'jpg_compress.training.linear',\n"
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
