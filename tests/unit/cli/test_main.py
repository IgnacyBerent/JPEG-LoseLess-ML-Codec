import importlib
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from jpg_compress.cli.main import main
from jpg_compress.contracts import (
    BenchmarkRequest,
    CompressRequest,
    DecompressRequest,
    EntropyBackendIdType,
    PredictorIdType,
)

main_module = importlib.import_module("jpg_compress.cli.main")


def test_main_compress_constructs_validated_request_and_calls_compress_file_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    constructed: list[CompressRequest] = []
    received: list[CompressRequest] = []

    def construct_compress_request(**kwargs: object) -> CompressRequest:
        request = CompressRequest.model_validate(kwargs)
        constructed.append(request)
        return request

    def fake_compress_file(request: CompressRequest) -> None:
        received.append(request)

    monkeypatch.setattr(main_module, "CompressRequest", construct_compress_request)
    monkeypatch.setattr(main_module, "compress_file", fake_compress_file)
    source = tmp_path / "input.ppm"
    output = tmp_path / "output.mjc"
    model = tmp_path / "model"

    main(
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
        ]
    )

    assert len(constructed) == 1
    assert received == constructed
    assert received[0] is constructed[0]
    assert received[0] == CompressRequest(
        input=source,
        output=output,
        predictor=PredictorIdType.LINEAR,
        entropy=EntropyBackendIdType.RANGE,
        model_path=model,
    )


def test_main_passes_exact_validated_requests_to_decompress_and_benchmark_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    constructed: list[DecompressRequest | BenchmarkRequest] = []
    received: list[object] = []

    def construct_decompress_request(**kwargs: object) -> DecompressRequest:
        request = DecompressRequest.model_validate(kwargs)
        constructed.append(request)
        return request

    def construct_benchmark_request(**kwargs: object) -> BenchmarkRequest:
        request = BenchmarkRequest.model_validate(kwargs)
        constructed.append(request)
        return request

    def record_request(request: object) -> None:
        received.append(request)

    monkeypatch.setattr(main_module, "DecompressRequest", construct_decompress_request)
    monkeypatch.setattr(main_module, "BenchmarkRequest", construct_benchmark_request)
    monkeypatch.setattr(main_module, "decompress_file", record_request)
    monkeypatch.setattr(main_module, "run_benchmark", record_request)
    container = tmp_path / "input.mjc"
    decoded = tmp_path / "decoded.ppm"
    folder = tmp_path / "dataset"
    out_csv = tmp_path / "benchmark.csv"

    main(["decompress", str(container), "-o", str(decoded)])
    main(["benchmark", str(folder), "--out", str(out_csv), "--limit", "2"])

    assert len(constructed) == 2
    assert received == constructed
    assert received[0] is constructed[0]
    assert received[1] is constructed[1]
    assert constructed[0] == DecompressRequest(input=container, output=decoded)
    assert constructed[1] == BenchmarkRequest(folder=folder, out=out_csv, limit=2)


def test_main_compress_rejects_explicit_model_for_loco_i_before_file_or_codec_work_fails(
    mocker: MockerFixture,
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

    with pytest.raises(ValueError, match="requires no model"):
        main(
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

    read_image.assert_not_called()
    construct_codec.assert_not_called()
    assert not output.exists()


def test_main_rejects_invalid_component_ids_and_non_positive_limits_before_work_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        main_module,
        "compress_file",
        lambda *_args, **_kwargs: pytest.fail("compress_file must not be called"),
    )
    monkeypatch.setattr(
        main_module,
        "run_benchmark",
        lambda *_args, **_kwargs: pytest.fail("run_benchmark must not be called"),
    )
    for args, fragment in (
        (
            ["compress", "input.ppm", "-o", "output.mjc", "--predictor", "bogus"],
            "invalid PredictorIdType value: 'bogus'",
        ),
        (
            ["compress", "input.ppm", "-o", "output.mjc", "--entropy", "bogus"],
            "invalid EntropyBackendIdType value: 'bogus'",
        ),
        (
            ["benchmark", str(tmp_path), "--limit", "0"],
            "Invalid benchmark request: limit: Input should be greater than 0",
        ),
        (
            ["benchmark", str(tmp_path), "--limit", "-1"],
            "Invalid benchmark request: limit: Input should be greater than 0",
        ),
    ):
        with pytest.raises(SystemExit) as exc_info:
            main(args)
        assert exc_info.value.code == 2
        assert fragment in capsys.readouterr().err
