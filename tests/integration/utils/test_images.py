import shutil
from pathlib import Path

import numpy as np
import pytest

from jpg_compress.utils.images import (
    png_to_ppm,
    ppm_to_png,
    read_image,
    read_ppm,
    write_image,
)
from tests.factories import DEFAULT_SEED, build_image, write_ppm

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg not installed")
@pytest.mark.integration
def test_ppm_png_ppm_conversion_via_ffmpeg_preserves_pixels_passes(tmp_path: Path) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED)
    source_ppm = write_ppm(tmp_path / "source.ppm", image)
    png_path = tmp_path / "converted.png"

    ppm_to_png(source_ppm, png_path)
    roundtrip_ppm = tmp_path / "roundtrip.ppm"
    png_to_ppm(png_path, roundtrip_ppm)

    np.testing.assert_array_equal(read_ppm(roundtrip_ppm), image)
    np.testing.assert_array_equal(read_image(png_path), image)


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg not installed")
@pytest.mark.integration
def test_write_image_and_read_image_png_roundtrip_preserves_pixels_passes(
    tmp_path: Path,
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED)
    png_path = tmp_path / "image.png"

    write_image(png_path, image)

    np.testing.assert_array_equal(read_image(png_path), image)
