import struct
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.utils.images import (
    parse_ppm,
    ppm_to_png,
    read_image,
    read_ppm,
    serialize_ppm,
    write_image,
    write_ppm,
)
from tests.factories import DEFAULT_SEED, build_image, build_ppm


def _ppm_with_header(header: bytes, image: np.ndarray) -> bytes:
    rgb = np.ascontiguousarray(image[..., [1, 0, 2]])
    return header + rgb.tobytes()


@pytest.mark.parametrize(
    "header",
    [
        b"P6\n2 1\n255\n",
        b"P6\t2 1\t255\t",
        b"# leading comment\nP6\n# between tokens\n2 1 # dimensions\n255\n",
        b"P6\r\n2\r\n1\r\n255\r\n",
        b"P6\n2 1\n255# trailing comment\n",
    ],
    ids=["canonical", "tabs-and-spaces", "comments", "crlf", "comment-after-maxval"],
)
def test_parse_ppm_accepts_whitespace_comments_and_crlf_passes(header: bytes) -> None:
    image = build_image(height=1, width=2, seed=DEFAULT_SEED)

    parsed = parse_ppm(_ppm_with_header(header, image))

    assert parsed.dtype == np.uint8
    assert parsed.shape == (1, 2, 3)
    np.testing.assert_array_equal(parsed, image)


def test_serialize_ppm_writes_canonical_p6_rgb_bytes_passes() -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)

    data = serialize_ppm(image)

    expected_header = b"P6\n3 2\n255\n"
    expected_payload = np.ascontiguousarray(image[..., [1, 0, 2]]).tobytes()
    assert data == expected_header + expected_payload
    np.testing.assert_array_equal(parse_ppm(data), image)


def test_write_ppm_and_read_ppm_roundtrip_losslessly_passes(tmp_path: Path) -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    path = tmp_path / "image.ppm"

    write_ppm(path, image)

    assert path.read_bytes() == serialize_ppm(image)
    np.testing.assert_array_equal(read_ppm(path), image)


@pytest.mark.parametrize(
    ("data", "error_type", "message"),
    [
        ("P6\n1 1\n255\nabc", TypeError, "PPM data must be bytes"),
        (b"", ValueError, "missing magic"),
        (b"P3\n1 1\n255\n\x00\x00\x00", ValueError, "Unsupported PPM magic"),
        (b"P6\n", ValueError, "missing width"),
        (b"P6\n2\n", ValueError, "missing height"),
        (b"P6\n2 1\n", ValueError, "missing maxval"),
        (b"P6\nx 1\n255\n", ValueError, "width must be a decimal integer"),
        (b"P6\n1 y\n255\n", ValueError, "height must be a decimal integer"),
        (b"P6\n1 1\nz\n", ValueError, "maxval must be a decimal integer"),
        (b"P6\n-1 1\n255\n", ValueError, "width must be a decimal integer"),
        (b"P6\n0 1\n255\n", ValueError, "width must be positive; got 0"),
        (b"P6\n1 0\n255\n", ValueError, "height must be positive; got 0"),
        (b"P6\n1 1\n0\n", ValueError, "maxval must be positive; got 0"),
        (b"P6\n1 1\n254\n\x00\x00\x00", ValueError, "Unsupported PPM maxval 254"),
        (b"P6\n1 1\n65535\n\x00\x00\x00", ValueError, "Unsupported PPM maxval 65535"),
        (b"P6\n1 1\n255", ValueError, "expected whitespace after maxval"),
        (
            b"P6\n1 1\n255\n\x01\x02",
            ValueError,
            r"Truncated PPM payload: expected 3 RGB byte\(s\) for 1x1, got 2\.",
        ),
        (
            b"P6\n1 1\n255\n\x01\x02\x03\x04",
            ValueError,
            r"Extra bytes in PPM payload: expected 3 RGB byte\(s\) for 1x1, got 4\.",
        ),
    ],
    ids=[
        "non-bytes",
        "empty",
        "wrong-magic",
        "missing-width",
        "missing-height",
        "missing-maxval",
        "non-integer-width",
        "non-integer-height",
        "non-integer-maxval",
        "negative-width",
        "zero-width",
        "zero-height",
        "zero-maxval",
        "maxval-254",
        "maxval-65535",
        "missing-whitespace-after-maxval",
        "truncated-payload",
        "extra-bytes",
    ],
)
def test_parse_ppm_rejects_malformed_input_fails(
    data: bytes | str,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        parse_ppm(cast(bytes, data))


@pytest.mark.parametrize(
    ("image", "error_type", "message"),
    [
        ([[[10, 20, 30]]], TypeError, r"must be a numpy\.ndarray"),
        (build_image(height=2, width=2, seed=DEFAULT_SEED)[..., 0], ValueError, "must have shape"),
        (
            build_image(height=2, width=2, seed=DEFAULT_SEED)[..., :2],
            ValueError,
            "must have 3 channels",
        ),
        (
            build_image(height=2, width=2, seed=DEFAULT_SEED).astype(np.int16),
            ValueError,
            "must have dtype uint8",
        ),
    ],
    ids=["non-array", "two-dimensional", "wrong-channel-count", "wrong-dtype"],
)
def test_serialize_ppm_rejects_invalid_canonical_buffers_fails(
    image: object,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        serialize_ppm(cast(np.ndarray, image))


@pytest.mark.parametrize(
    "suffix",
    [".jpg", ".bmp", ".gif", ""],
    ids=["jpg", "bmp", "gif", "no-extension"],
)
def test_read_and_write_image_reject_unsupported_extensions_fails(
    tmp_path: Path,
    suffix: str,
) -> None:
    path = tmp_path / f"image{suffix}"
    image = build_image(height=1, width=1, seed=DEFAULT_SEED)

    with pytest.raises(ValueError, match="Unsupported image extension"):
        read_image(path)
    with pytest.raises(ValueError, match="Unsupported image extension"):
        write_image(path, image)


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(1, ["ffmpeg"]),
        FileNotFoundError("ffmpeg"),
    ],
    ids=["nonzero-exit", "missing-tool"],
)
def test_ppm_to_png_wraps_ffmpeg_failure_as_runtime_error_fails(
    tmp_path: Path,
    mocker: MockerFixture,
    error: Exception,
) -> None:
    source = build_ppm(tmp_path / "source.ppm")
    target = tmp_path / "image.png"
    run_cmd = mocker.patch("jpg_compress.utils.images.run_cmd", side_effect=error)

    with pytest.raises(RuntimeError, match=r"Failed to convert PPM .* to PNG .* with ffmpeg"):
        ppm_to_png(source, target)

    assert run_cmd.call_count == 1


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(1, ["ffmpeg"]),
        FileNotFoundError("ffmpeg"),
    ],
    ids=["nonzero-exit", "missing-tool"],
)
def test_read_image_png_wraps_ffmpeg_failure_as_runtime_error_fails(
    tmp_path: Path,
    mocker: MockerFixture,
    error: Exception,
) -> None:
    png_path = tmp_path / "image.png"
    png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 2, 1))
    run_cmd = mocker.patch("jpg_compress.utils.images.run_cmd", side_effect=error)

    with pytest.raises(RuntimeError, match=r"Failed to convert PNG .* to PPM .* with ffmpeg"):
        read_image(png_path)

    assert run_cmd.call_count == 1
