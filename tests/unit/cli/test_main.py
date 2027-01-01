import importlib
from pathlib import Path

import pytest

from jpg_compress.cli.main import main

main_module = importlib.import_module("jpg_compress.cli.main")


def test_main_compress_constructs_validated_request_and_calls_compress_file_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[Path, Path, str, str, str | None]] = []

    def fake_compress_file(
        input_path: Path,
        output_path: Path,
        *,
        predictor: str,
        entropy: str,
        model: str | None = None,
    ) -> None:
        calls.append((input_path, output_path, predictor, entropy, model))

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

    assert calls == [(source, output, "linear", "range", str(model))]


@pytest.mark.parametrize(
    "args",
    [
        ["compress", "input.ppm", "-o", "output.mjc", "--predictor", "bogus"],
        ["compress", "input.ppm", "-o", "output.mjc", "--entropy", "bogus"],
    ],
    ids=["predictor", "entropy"],
)
def test_main_compress_rejects_unknown_component_ids_before_io_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
) -> None:
    monkeypatch.setattr(
        main_module,
        "compress_file",
        lambda *_args, **_kwargs: pytest.fail("compress_file must not be called"),
    )

    with pytest.raises(SystemExit) as exc_info:
        main(args)

    assert exc_info.value.code == 2
    assert "invalid choice: 'bogus'" in capsys.readouterr().err


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_main_benchmark_rejects_non_positive_limit_via_request_schema_fails(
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
    assert "Invalid benchmark request: limit: Input should be greater than 0" in (
        capsys.readouterr().err
    )
