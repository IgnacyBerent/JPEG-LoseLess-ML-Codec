import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jpg_compress.cli.main import main
from jpg_compress.contracts import EntropyBackendIdType, PredictorIdType
from jpg_compress.format import read_container
from jpg_compress.utils.images import read_image
from tests.factories import (
    DEFAULT_SEED,
    build_container_bytes,
    build_image,
    write_png,
    write_ppm,
)

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None


@pytest.mark.integration
@pytest.mark.parametrize(
    "entropy",
    ["rans", "range", "golomb_rice"],
    ids=["rans", "range", "golomb-rice"],
)
def test_cli_main_ppm_roundtrip_with_loco_i_and_selectable_entropy_passes(
    tmp_path: Path,
    entropy: str,
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED)
    source = write_ppm(tmp_path / f"input-{entropy}.ppm", image)
    container = tmp_path / f"{entropy}.mjc"
    output = tmp_path / f"{entropy}.ppm"

    compress_result = main(
        [
            "compress",
            str(source),
            "-o",
            str(container),
            "--predictor",
            "loco_i",
            "--entropy",
            entropy,
        ]
    )
    decompress_result = main(["decompress", str(container), "-o", str(output)])

    assert compress_result == 0
    assert decompress_result == 0
    header, _payload = read_container(container)
    assert header.predictor is PredictorIdType.LOCO_I
    assert header.entropy is EntropyBackendIdType(entropy)
    assert (header.width, header.height) == (5, 4)
    np.testing.assert_array_equal(read_image(output), image)


@pytest.mark.integration
@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg not installed")
def test_cli_main_png_roundtrip_with_loco_i_preserves_pixels_passes(tmp_path: Path) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 4)
    source = write_png(tmp_path / "input.png", image)
    container = tmp_path / "png.mjc"
    output = tmp_path / "decoded.png"

    compress_result = main(["compress", str(source), "-o", str(container)])
    decompress_result = main(["decompress", str(container), "-o", str(output)])

    assert compress_result == 0
    assert decompress_result == 0
    np.testing.assert_array_equal(read_image(output), image)


@pytest.mark.integration
def test_cli_main_corrupt_container_exits_one_without_output_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 1)
    source = write_ppm(tmp_path / "input.ppm", image)
    container = tmp_path / "corrupt.mjc"
    output = tmp_path / "decoded.ppm"
    assert main(["compress", str(source), "-o", str(container)]) == 0
    capsys.readouterr()
    corrupted = bytearray(container.read_bytes())
    corrupted[-1] ^= 0xFF
    container.write_bytes(bytes(corrupted))

    result = main(["decompress", str(container), "-o", str(output)])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert "Suma kontrolna CRC32" in captured.err
    assert "Traceback" not in captured.err
    assert not output.exists()


@pytest.mark.integration
def test_cli_main_missing_ml_bundle_on_compress_exits_one_with_clear_stderr_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 2)
    source = write_ppm(tmp_path / "input.ppm", image)
    container = tmp_path / "linear.mjc"
    missing_root = tmp_path / "missing-models"

    result = main(
        [
            "compress",
            str(source),
            "-o",
            str(container),
            "--predictor",
            "linear",
            "--models-root",
            str(missing_root),
        ]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert "Model bundle directory does not exist" in captured.err
    assert "Traceback" not in captured.err
    assert not container.exists()


@pytest.mark.integration
def test_cli_main_missing_ml_bundle_on_decompress_exits_one_with_clear_stderr_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    container = tmp_path / "linear.mjc"
    container.write_bytes(build_container_bytes(predictor="linear"))
    output = tmp_path / "decoded.ppm"
    missing_root = tmp_path / "missing-models"

    result = main(
        [
            "decompress",
            str(container),
            "-o",
            str(output),
            "--models-root",
            str(missing_root),
        ]
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
    assert "Model bundle directory does not exist" in captured.err
    assert "Traceback" not in captured.err
    assert not output.exists()


@pytest.mark.integration
def test_python_m_jpg_compress_propagates_exit_status_and_roundtrips_ppm_passes(
    tmp_path: Path,
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 3)
    source = write_ppm(tmp_path / "input.ppm", image)
    container = tmp_path / "module.mjc"
    output = tmp_path / "decoded.ppm"

    compress_result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "jpg_compress",
            "compress",
            str(source),
            "-o",
            str(container),
            "--predictor",
            "loco_i",
            "--entropy",
            "golomb_rice",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    decompress_result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "jpg_compress",
            "decompress",
            str(container),
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert compress_result.returncode == 0, compress_result.stderr
    assert compress_result.stderr == ""
    assert decompress_result.returncode == 0, decompress_result.stderr
    assert decompress_result.stderr == ""
    np.testing.assert_array_equal(read_image(output), image)
