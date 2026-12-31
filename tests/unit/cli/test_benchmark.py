from pathlib import Path

import pytest

from jpg_compress.cli import benchmark as benchmark_module
from jpg_compress.cli.benchmark import CODECS
from jpg_compress.cli.main import build_parser
from jpg_compress.codecs import BENCHMARK_CODECS, OWN_CODECS, own as own_module

EXTERNAL_CODECS = [
    "Raw (PPM)",
    "PNG (orig)",
    "PNG (opt)",
    "JPG (Q95)",
    "LJPEG (p4)",
    "JPEG-LS",
]


def test_codec_registries_are_separate_and_composed_in_order() -> None:
    assert list(BENCHMARK_CODECS) == EXTERNAL_CODECS
    assert list(OWN_CODECS) == ["Own/loco_i/golomb_rice"]
    assert list(CODECS) == [*EXTERNAL_CODECS, "Own/loco_i/golomb_rice"]
    assert CODECS["Own/loco_i/golomb_rice"] is OWN_CODECS["Own/loco_i/golomb_rice"]


def test_encode_custom_forwards_injected_predictor_and_entropy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[Path, Path, str, str]] = []

    def fake_compress_file(
        input_path: Path,
        output_path: Path,
        *,
        predictor: str,
        entropy: str,
    ) -> None:
        calls.append((input_path, output_path, predictor, entropy))

    monkeypatch.setattr(own_module, "compress_file", fake_compress_file)
    png_path = tmp_path / "input.png"
    ppm_path = tmp_path / "input.ppm"

    out_path, elapsed = own_module.encode_custom(
        png_path,
        ppm_path,
        tmp_path,
        predictor="linear",
        entropy="range",
    )

    assert out_path == tmp_path / "out.mjc"
    assert elapsed >= 0.0
    assert calls == [(ppm_path, out_path, "linear", "range")]


def test_registered_own_codec_binds_stage_one_components(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[Path, Path, str, str]] = []

    def fake_compress_file(
        input_path: Path,
        output_path: Path,
        *,
        predictor: str,
        entropy: str,
    ) -> None:
        calls.append((input_path, output_path, predictor, entropy))

    monkeypatch.setattr(own_module, "compress_file", fake_compress_file)
    encode_fn = OWN_CODECS["Own/loco_i/golomb_rice"]
    png_path = tmp_path / "input.png"
    ppm_path = tmp_path / "input.ppm"

    out_path, elapsed = encode_fn(png_path, ppm_path, tmp_path)

    assert out_path == tmp_path / "out.mjc"
    assert elapsed >= 0.0
    assert calls == [(ppm_path, out_path, "loco_i", "golomb_rice")]


def _fake_benchmark_row(file_name: str) -> dict[str, object]:
    return {
        "file": file_name,
        "width": 1,
        "height": 1,
        "codec": "Raw (PPM)",
        "size_bytes": 3,
        "size_kb": 0.0,
        "bpp": 24.0,
        "ratio": 1.0,
        "savings_pct": 0.0,
        "time_s": 0.0,
        "mp_per_s": 1.0,
    }


def test_benchmark_parser_accepts_limit_and_defaults_to_none(tmp_path: Path) -> None:
    parser = build_parser()

    limited = parser.parse_args(["benchmark", str(tmp_path), "--limit", "2"])
    default = parser.parse_args(["benchmark", str(tmp_path)])

    assert limited.limit == 2
    assert default.limit is None


def test_run_benchmark_limit_selects_first_n_images(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("03.png", "01.png", "02.png"):
        (tmp_path / name).write_bytes(b"")
    calls: list[str] = []

    def fake_benchmark_image(png_path: Path, _tmp_dir: Path) -> list[dict[str, object]]:
        calls.append(png_path.name)
        return [_fake_benchmark_row(png_path.name)]

    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)
    monkeypatch.setattr(benchmark_module, "benchmark_image", fake_benchmark_image)
    out = tmp_path / "out.csv"

    df = benchmark_module.run_benchmark(tmp_path, out, limit=2)

    assert calls == ["01.png", "02.png"]
    assert list(df["file"]) == ["01.png", "02.png"]
    assert out.is_file()


@pytest.mark.parametrize("limit", [0, -1])
def test_run_benchmark_rejects_non_positive_limit(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    limit: int,
) -> None:
    (tmp_path / "01.png").write_bytes(b"")
    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)

    def fail_if_called(_png_path: Path, _tmp_dir: Path) -> list[dict[str, object]]:
        raise AssertionError("benchmark_image should not be called")

    monkeypatch.setattr(benchmark_module, "benchmark_image", fail_if_called)

    with pytest.raises(SystemExit) as exc_info:
        benchmark_module.run_benchmark(tmp_path, tmp_path / "out.csv", limit=limit)

    assert exc_info.value.code == 1
    assert "greater than 0" in capsys.readouterr().err


def test_run_benchmark_rejects_limit_larger_than_image_count(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    for name in ("01.png", "02.png"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)

    with pytest.raises(SystemExit) as exc_info:
        benchmark_module.run_benchmark(tmp_path, tmp_path / "out.csv", limit=3)

    assert exc_info.value.code == 1
    assert "exceeds the number of PNG files (2)" in capsys.readouterr().err
