import importlib
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from jpg_compress.cli import application as application_module, benchmark as benchmark_module
from jpg_compress.cli.composition import CompositionSession
from jpg_compress.cli.main import build_parser, main
from jpg_compress.contracts import (
    BenchmarkRequest,
    CompressRequest,
    DecompressRequest,
    EntropyBackendIdType,
    PredictorIdType,
)
from tests.factories import (
    DEFAULT_SEED,
    build_container_bytes,
    build_image,
    build_model_bundle,
    write_linear_bundle,
)

main_module = importlib.import_module("jpg_compress.cli.main")


def test_build_parser_compress_defaults_and_documented_options_passes(tmp_path: Path) -> None:
    parser = build_parser()
    default_args = parser.parse_args(["compress", "input.ppm", "-o", "output.mjc"])
    assert default_args.command == "compress"
    assert default_args.input == Path("input.ppm")
    assert default_args.output == Path("output.mjc")
    assert default_args.predictor == "loco_i"
    assert default_args.entropy == "rans"
    assert default_args.model is None
    assert default_args.models_root == Path("models")

    model = tmp_path / "custom" / "linear" / "v1"
    models_root = tmp_path / "models-alt"
    args = parser.parse_args(
        [
            "compress",
            "input.ppm",
            "--output",
            "output.mjc",
            "--predictor",
            "masked_cnn",
            "--entropy",
            "golomb_rice",
            "--model",
            str(model),
            "--models-root",
            str(models_root),
        ]
    )
    assert args.input == Path("input.ppm")
    assert args.output == Path("output.mjc")
    assert args.predictor == "masked_cnn"
    assert args.entropy == "golomb_rice"
    assert args.model == model
    assert args.models_root == models_root


@pytest.mark.parametrize(
    "predictor",
    ["loco_i", "linear", "gbdt", "masked_cnn"],
    ids=["loco-i", "linear", "gbdt", "masked-cnn"],
)
def test_build_parser_accepts_documented_predictor_choices_passes(predictor: str) -> None:
    args = build_parser().parse_args(
        ["compress", "input.ppm", "-o", "output.mjc", "--predictor", predictor]
    )

    assert args.predictor == predictor


@pytest.mark.parametrize(
    "entropy",
    ["rans", "range", "golomb_rice"],
    ids=["rans", "range", "golomb-rice"],
)
def test_build_parser_accepts_documented_entropy_choices_passes(entropy: str) -> None:
    args = build_parser().parse_args(
        ["compress", "input.ppm", "-o", "output.mjc", "--entropy", entropy]
    )

    assert args.entropy == entropy


def test_build_parser_decompress_defaults_and_models_root_option_passes(tmp_path: Path) -> None:
    parser = build_parser()
    default_args = parser.parse_args(["decompress", "input.mjc", "-o", "output.png"])
    assert default_args.command == "decompress"
    assert default_args.input == Path("input.mjc")
    assert default_args.output == Path("output.png")
    assert default_args.models_root == Path("models")
    assert not hasattr(default_args, "predictor")
    assert not hasattr(default_args, "entropy")
    assert not hasattr(default_args, "model")

    models_root = tmp_path / "models-alt"
    args = parser.parse_args(
        [
            "decompress",
            "input.mjc",
            "--output",
            "output.ppm",
            "--models-root",
            str(models_root),
        ]
    )
    assert args.output == Path("output.ppm")
    assert args.models_root == models_root


@pytest.mark.parametrize(
    ("command", "fragments"),
    [
        (
            "compress",
            (
                "--predictor",
                "--entropy",
                "--model",
                "--models-root",
                "loco_i,linear,gbdt,masked_cnn",
                "golomb_rice,range,rans",
                "uv sync --group models",
            ),
        ),
        (
            "decompress",
            (
                "--output",
                "--models-root",
                "uv sync --group models",
            ),
        ),
    ],
    ids=["compress", "decompress"],
)
def test_main_help_documents_codec_options_and_models_group_passes(
    capsys: pytest.CaptureFixture[str],
    command: str,
    fragments: tuple[str, ...],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main([command, "--help"])

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    for fragment in fragments:
        assert fragment in captured.out


def test_main_compress_constructs_validated_request_and_calls_compress_file_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    constructed: list[CompressRequest] = []
    calls: list[tuple[str, CompressRequest]] = []

    def construct_compress_request(**kwargs: object) -> CompressRequest:
        request = CompressRequest.model_validate(kwargs)
        constructed.append(request)
        return request

    def record_validate(request: CompressRequest) -> None:
        calls.append(("validate", request))

    def record_compress(request: CompressRequest) -> None:
        calls.append(("compress", request))

    monkeypatch.setattr(main_module, "CompressRequest", construct_compress_request)
    monkeypatch.setattr(main_module, "validate_compress_request", record_validate)
    monkeypatch.setattr(main_module, "compress_file", record_compress)
    source = tmp_path / "input.ppm"
    output = tmp_path / "output.mjc"
    model = tmp_path / "model"
    models_root = tmp_path / "models-alt"

    result = main(
        [
            "compress",
            str(source),
            "-o",
            str(output),
            "--predictor",
            "linear",
            "--entropy",
            "range",
            "--model",
            str(model),
            "--models-root",
            str(models_root),
        ]
    )

    assert result == 0
    assert len(constructed) == 1
    assert constructed[0] == CompressRequest(
        input=source,
        output=output,
        predictor=PredictorIdType.LINEAR,
        entropy=EntropyBackendIdType.RANGE,
        model_path=model,
        models_root=models_root,
    )
    assert calls == [
        ("validate", constructed[0]),
        ("compress", constructed[0]),
    ]


def test_main_passes_exact_validated_requests_to_decompress_and_benchmark_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    constructed: list[DecompressRequest | BenchmarkRequest] = []
    events: list[tuple[str, object]] = []

    def construct_decompress_request(**kwargs: object) -> DecompressRequest:
        request = DecompressRequest.model_validate(kwargs)
        constructed.append(request)
        return request

    def construct_benchmark_request(**kwargs: object) -> BenchmarkRequest:
        request = BenchmarkRequest.model_validate(kwargs)
        constructed.append(request)
        return request

    def record_validate(request: DecompressRequest) -> None:
        events.append(("validate", request))

    def record_request(request: object) -> None:
        events.append(("run", request))

    monkeypatch.setattr(main_module, "DecompressRequest", construct_decompress_request)
    monkeypatch.setattr(main_module, "BenchmarkRequest", construct_benchmark_request)
    monkeypatch.setattr(main_module, "validate_decompress_request", record_validate)
    monkeypatch.setattr(main_module, "decompress_file", record_request)
    monkeypatch.setattr(main_module, "run_benchmark", record_request)
    container = tmp_path / "input.mjc"
    decoded = tmp_path / "decoded.ppm"
    models_root = tmp_path / "models-alt"
    folder = tmp_path / "dataset"
    out_csv = tmp_path / "benchmark.csv"

    decompress_result = main(
        [
            "decompress",
            str(container),
            "-o",
            str(decoded),
            "--models-root",
            str(models_root),
        ]
    )
    benchmark_result = main(
        [
            "benchmark",
            str(folder),
            "--out",
            str(out_csv),
            "--limit",
            "2",
            "--models-root",
            str(models_root),
        ]
    )

    assert decompress_result == 0
    assert benchmark_result == 0
    assert constructed == [
        DecompressRequest(input=container, output=decoded, models_root=models_root),
        BenchmarkRequest(folder=folder, out=out_csv, limit=2, models_root=models_root),
    ]
    assert events == [
        ("validate", constructed[0]),
        ("run", constructed[0]),
        ("run", constructed[1]),
    ]


def test_main_compress_rejects_explicit_model_for_loco_i_before_file_or_codec_work_fails(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    read_image = mocker.patch(
        "jpg_compress.cli.application.read_image",
        side_effect=AssertionError("image must not be read"),
    )
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    source = tmp_path / "missing.ppm"
    output = tmp_path / "must-not-exist.mjc"
    model = tmp_path / "models" / "linear" / "v1"

    result = main(
        [
            "compress",
            str(source),
            "-o",
            str(output),
            "--predictor",
            "loco_i",
            "--entropy",
            "golomb_rice",
            "--model",
            str(model),
        ]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: Predictor 'loco_i' requires no model;")
    assert "explicit --model" in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    read_image.assert_not_called()
    construct_codec.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize(
    ("option", "value", "expected_message"),
    [
        (
            "--predictor",
            "bogus",
            (
                "Error: Unknown predictor ID 'bogus'; expected one of: "
                "loco_i, linear, gbdt, masked_cnn.\n"
            ),
        ),
        (
            "--entropy",
            "bogus",
            (
                "Error: Unknown entropy coder ID 'bogus'; expected one of: "
                "golomb_rice, range, rans.\n"
            ),
        ),
    ],
    ids=["unknown-predictor", "unknown-entropy"],
)
def test_main_compress_rejects_unknown_component_ids_with_exit_one_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    option: str,
    value: str,
    expected_message: str,
) -> None:
    monkeypatch.setattr(
        main_module,
        "compress_file",
        lambda *_args, **_kwargs: pytest.fail("compress_file must not be called"),
    )
    output = tmp_path / "output.mjc"

    result = main(["compress", str(tmp_path / "input.ppm"), "-o", str(output), option, value])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err == expected_message
    assert "Traceback" not in captured.err
    assert not output.exists()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["compress", "input.ppm"],
        ["decompress", "input.mjc"],
        ["decompress", "input.mjc", "-o", "output.ppm", "--predictor", "loco_i"],
        ["compress", "input.ppm", "-o", "output.mjc", "--unknown"],
    ],
    ids=[
        "missing-command",
        "compress-missing-output",
        "decompress-missing-output",
        "decompress-rejects-predictor-option",
        "unknown-option",
    ],
)
def test_main_argparse_usage_errors_exit_two_fails(
    capsys: pytest.CaptureFixture[str],
    args: list[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(args)

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage: jpg-compress" in captured.err


@pytest.mark.parametrize("limit", ["0", "-1"], ids=["zero", "negative"])
def test_main_benchmark_rejects_non_positive_limits_with_usage_exit_two_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    limit: str,
) -> None:
    monkeypatch.setattr(
        main_module,
        "run_benchmark",
        lambda *_args, **_kwargs: pytest.fail("run_benchmark must not be called"),
    )

    with pytest.raises(SystemExit) as exc_info:
        main(["benchmark", str(tmp_path), "--limit", limit])

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Invalid benchmark request: limit: Input should be greater than 0" in captured.err


@pytest.mark.parametrize(
    ("command", "input_suffix", "output_suffix"),
    [
        ("compress", ".ppm", ".mjc"),
        ("decompress", ".mjc", ".ppm"),
    ],
    ids=["compress", "decompress"],
)
def test_main_missing_input_file_exits_one_with_concise_stderr_fails(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    command: str,
    input_suffix: str,
    output_suffix: str,
) -> None:
    source = tmp_path / f"missing{input_suffix}"
    output = tmp_path / f"output{output_suffix}"

    result = main([command, str(source), "-o", str(output)])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert str(source) in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    assert not output.exists()


@pytest.mark.parametrize(
    ("command", "input_name", "output_name", "fragment"),
    [
        ("compress", "input.jpg", "output.mjc", "Unsupported image extension '.jpg'"),
        ("compress", "input.ppm", "output.png", "Unsupported container extension '.png'"),
        ("decompress", "input.ppm", "output.ppm", "Unsupported container extension '.ppm'"),
        ("decompress", "input.mjc", "output.bmp", "Unsupported image extension '.bmp'"),
    ],
    ids=[
        "compress-input",
        "compress-output",
        "decompress-input",
        "decompress-output",
    ],
)
def test_main_unsupported_extensions_exit_one_with_clear_stderr_fails(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    command: str,
    input_name: str,
    output_name: str,
    fragment: str,
) -> None:
    source = tmp_path / input_name
    output = tmp_path / output_name

    result = main([command, str(source), "-o", str(output)])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert fragment in captured.err
    assert "Traceback" not in captured.err
    assert not output.exists()


@pytest.mark.parametrize(
    ("case", "expected_fragment"),
    [
        ("missing-default-root", "Model bundle directory does not exist"),
        ("invalid-bundle-hash", "Model bundle hash mismatch"),
        ("mismatched-bundle-method", "Model reference method mismatch"),
        ("missing-explicit-path", "Model bundle directory does not exist"),
    ],
    ids=[
        "missing-default-root",
        "invalid-bundle-hash",
        "mismatched-bundle-method",
        "missing-explicit-path",
    ],
)
def test_main_reports_model_bundle_failures_with_exit_one_fails(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    case: str,
    expected_fragment: str,
) -> None:
    read_image = mocker.patch.object(
        application_module,
        "read_image",
        side_effect=AssertionError("image must not be read before bundle validation"),
    )
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed for invalid bundle"),
    )
    source = tmp_path / "input.ppm"
    output = tmp_path / "output.mjc"
    args = ["compress", str(source), "-o", str(output), "--predictor", "linear"]
    if case == "missing-default-root":
        args.extend(["--models-root", str(tmp_path / "missing-models")])
    elif case == "invalid-bundle-hash":
        models_root = tmp_path / "models"
        build_model_bundle(models_root, method="linear", version="v1", mismatch="bundle_hash")
        args.extend(["--models-root", str(models_root)])
    elif case == "mismatched-bundle-method":
        bundle = build_model_bundle(tmp_path / "wrong-method", method="gbdt", version="v1")
        args.extend(["--model", str(bundle)])
    else:
        args.extend(["--model", str(tmp_path / "missing-bundle")])

    result = main(args)

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert expected_fragment in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    read_image.assert_not_called()
    construct_codec.assert_not_called()
    assert not output.exists()


def test_main_benchmark_reports_missing_model_bundle_with_path_and_exit_one_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)
    folder = tmp_path / "images"
    folder.mkdir()
    (folder / "01.png").write_bytes(b"")
    out_csv = tmp_path / "benchmark.csv"
    missing_root = tmp_path / "missing-models"

    result = main(
        [
            "benchmark",
            str(folder),
            "--out",
            str(out_csv),
            "--models-root",
            str(missing_root),
        ]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert "Model bundle directory does not exist" in captured.err
    assert str(missing_root / "linear" / "v1") in captured.err
    assert "linear" in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    assert not out_csv.exists()


def test_main_reports_missing_torch_for_masked_cnn_with_models_group_hint_fails(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def installed_version(name: str) -> str:
        if name == "torch":
            raise PackageNotFoundError(name)
        return "2.6.0"

    models_root = tmp_path / "models"
    build_model_bundle(models_root, method="masked_cnn", version="v1")
    mocker.patch(
        "jpg_compress.format.artifacts.installed_distribution_version",
        side_effect=installed_version,
    )
    read_image = mocker.patch.object(
        application_module,
        "read_image",
        side_effect=AssertionError("image must not be read before torch check"),
    )
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed without torch"),
    )
    source = tmp_path / "input.ppm"
    output = tmp_path / "output.mjc"

    result = main(
        [
            "compress",
            str(source),
            "-o",
            str(output),
            "--predictor",
            "masked_cnn",
            "--models-root",
            str(models_root),
        ]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert "PyTorch is required" in captured.err
    assert "uv sync --group models" in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    read_image.assert_not_called()
    construct_codec.assert_not_called()
    assert not output.exists()


def test_main_reports_corrupt_container_crc_with_exit_one_and_no_output_fails(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    container = tmp_path / "corrupt.mjc"
    container.write_bytes(build_container_bytes(payload=b"payload-bytes", crc32=0))
    output = tmp_path / "decoded.ppm"
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed for corrupt container"),
    )

    result = main(["decompress", str(container), "-o", str(output)])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert "Suma kontrolna CRC32" in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    construct_codec.assert_not_called()
    assert not output.exists()


def test_main_reports_decode_bounds_error_with_exit_one_and_no_output_fails(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    message = (
        "Decoded sample out of range at (channel=0, row=0, col=0): "
        "256 is not in [0, 255]; corrupt or mismatched payload."
    )
    decode_image = mocker.patch.object(
        application_module,
        "decode_image",
        side_effect=ValueError(message),
    )
    write_image = mocker.patch.object(
        application_module,
        "write_image",
        side_effect=AssertionError("output must not be written after decode failure"),
    )
    container = tmp_path / "input.mjc"
    output = tmp_path / "decoded.ppm"

    result = main(["decompress", str(container), "-o", str(output)])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err == f"Error: {message}\n"
    assert "Traceback" not in captured.err
    assert decode_image.call_count == 1
    decode_args, decode_kwargs = decode_image.call_args
    assert decode_args == (container,)
    assert decode_kwargs["models_root"] == Path("models")
    assert isinstance(decode_kwargs["session"], CompositionSession)
    write_image.assert_not_called()
    assert not output.exists()


def test_main_reports_tool_conversion_failure_with_exit_one_fails(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    message = "Failed to convert PNG input.png to PPM image.ppm with ffmpeg."
    read_image = mocker.patch.object(
        application_module,
        "read_image",
        side_effect=RuntimeError(message),
    )
    source = tmp_path / "input.png"
    output = tmp_path / "output.mjc"

    result = main(["compress", str(source), "-o", str(output)])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err == f"Error: {message}\n"
    assert "Traceback" not in captured.err
    read_image.assert_called_once_with(source)
    assert not output.exists()


def test_main_compress_resolves_ml_bundle_from_models_root_and_forwards_options_passes(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    models_root = tmp_path / "models"
    _, metadata = write_linear_bundle(models_root)
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    source = tmp_path / "input.ppm"
    output = tmp_path / "output.mjc"
    read_image = mocker.patch.object(application_module, "read_image", return_value=image)
    encode_image = mocker.patch.object(application_module, "encode_image")

    result = main(
        [
            "compress",
            str(source),
            "-o",
            str(output),
            "--predictor",
            "linear",
            "--entropy",
            "range",
            "--models-root",
            str(models_root),
        ]
    )

    assert result == 0
    read_image.assert_called_once_with(source)
    assert encode_image.call_count == 1
    encode_args, encode_kwargs = encode_image.call_args
    assert encode_args == (image, output)
    session = encode_kwargs["session"]
    assert isinstance(session, CompositionSession)
    assert len(session.prepared_selections) == 1
    selection = session.prepared_selections[0]
    assert selection.predictor_id is PredictorIdType.LINEAR
    assert selection.entropy_id is EntropyBackendIdType.RANGE
    assert selection.model is None
    assert selection.models_root == models_root
    referenced = session.selection_with_model_reference(selection)
    assert (referenced.model_id, referenced.model_version, referenced.model_hash) == (
        "linear",
        "v1",
        metadata.bundle_hash,
    )
    assert encode_kwargs == {
        "predictor_id": PredictorIdType.LINEAR,
        "entropy_id": EntropyBackendIdType.RANGE,
        "model": None,
        "models_root": models_root,
        "session": session,
    }
    assert not output.exists()
