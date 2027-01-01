import math
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from jpg_compress.cli.application import compress_file, decompress_file
from jpg_compress.contracts import (
    CompressRequest,
    DecompressRequest,
    EntropyBackendIdType,
    PredictorIdType,
)
from jpg_compress.utils.images import read_image, read_ppm
from tests.factories import write_ppm

ROOT = Path(__file__).resolve().parents[3]
DATASET_IMAGE = ROOT / "dataset" / "01.png"
FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None


@pytest.mark.skipif(
    not DATASET_IMAGE.is_file(),
    reason="Kodak dataset image dataset/01.png unavailable",
)
@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg not installed")
@pytest.mark.integration
def test_checkpoint1_benchmark_loco_i_golomb_rice_roundtrip_is_lossless_passes(
    tmp_path: Path,
) -> None:
    original = read_image(DATASET_IMAGE)
    source_ppm = write_ppm(tmp_path / "source.ppm", original)
    container = tmp_path / "checkpoint1.mjc"

    start = time.perf_counter()
    compress_file(
        CompressRequest(
            input=source_ppm,
            output=container,
            predictor=PredictorIdType.LOCO_I,
            entropy=EntropyBackendIdType.GOLOMB_RICE,
        )
    )
    encode_seconds = time.perf_counter() - start

    output_ppm = tmp_path / "decoded.ppm"
    start = time.perf_counter()
    decompress_file(DecompressRequest(input=container, output=output_ppm))
    decode_seconds = time.perf_counter() - start

    decoded = read_ppm(output_ppm)
    np.testing.assert_array_equal(decoded, original)
    height, width, channels = original.shape
    assert channels == 3
    size_bytes = container.stat().st_size
    bits_per_subpixel = size_bytes * 8 / (height * width * channels)
    assert size_bytes > 0
    assert math.isfinite(bits_per_subpixel)
    assert bits_per_subpixel > 0
    assert encode_seconds > 0
    assert decode_seconds > 0
