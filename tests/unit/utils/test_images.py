import struct
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.utils import images as images_module
from jpg_compress.utils.images import (
    get_png_dimensions,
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
    "case",
    ["canonical", "comments", "crlf"],
    ids=["canonical", "comments", "crlf"],
)
def test_parse_ppm_accepts_valid_headers_passes(case: str) -> None:
    image = build_image(height=1, width=2, seed=DEFAULT_SEED)
    headers = {
        "canonical": (b"P6\n2 1\n255\n", b"P6\t2 1\t255\t"),
        "comments": (
            b"# leading comment\nP6\n# between tokens\n2 1 # dimensions\n255\n",
            b"P6\n2 1\n255# trailing comment\n",
        ),
        "crlf": (b"P6\r\n2\r\n1\r\n255\r\n",),
    }[case]
    for header in headers:
        parsed = parse_ppm(_ppm_with_header(header, image))
        assert parsed.dtype == np.uint8
        assert parsed.shape == (1, 2, 3)
        np.testing.assert_array_equal(parsed, image)


def test_serialize_write_read_and_image_dispatch_roundtrip_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    data = serialize_ppm(image)
    assert data == b"P6\n3 2\n255\n" + np.ascontiguousarray(image[..., [1, 0, 2]]).tobytes()
    np.testing.assert_array_equal(parse_ppm(data), image)

    path = tmp_path / "image.ppm"
    write_ppm(path, image)
    assert path.read_bytes() == data
    np.testing.assert_array_equal(read_ppm(path), image)
    np.testing.assert_array_equal(read_image(path), image)

    write_path = tmp_path / "written.ppm"
    write_image(write_path, image)
    np.testing.assert_array_equal(read_image(write_path), image)
    converted: list[tuple[Path, Path]] = []
    monkeypatch.setattr(
        images_module,
        "ppm_to_png",
        lambda ppm_path, png_path: converted.append((ppm_path, png_path)),
    )
    write_image(tmp_path / "written.png", image)
    assert len(converted) == 1
    assert converted[0][1] == tmp_path / "written.png"


@pytest.mark.parametrize(
    ("case", "error_type"),
    [
        ("non-bytes", TypeError),
        ("empty", ValueError),
        ("wrong-magic", ValueError),
        ("malformed-header", ValueError),
        ("unsupported-maxval", ValueError),
        ("missing-whitespace", ValueError),
        ("truncated-payload", ValueError),
        ("extra-bytes", ValueError),
    ],
    ids=[
        "non-bytes",
        "empty",
        "wrong-magic",
        "malformed-header",
        "unsupported-maxval",
        "missing-whitespace",
        "truncated-payload",
        "extra-bytes",
    ],
)
def test_parse_ppm_rejects_malformed_input_fails(case: str, error_type: type[Exception]) -> None:
    if case == "non-bytes":
        with pytest.raises(TypeError, match="PPM data must be bytes"):
            parse_ppm(cast(bytes, "P6\n1 1\n255\nabc"))
        return
    cases: list[tuple[bytes, str]] = []
    if case == "empty":
        cases = [(b"", "missing magic")]
    elif case == "wrong-magic":
        cases = [(b"P3\n1 1\n255\n\x00\x00\x00", "Unsupported PPM magic")]
    elif case == "malformed-header":
        cases = [
            (b"P6\n", "missing width"),
            (b"P6\n2\n", "missing height"),
            (b"P6\n2 1\n", "missing maxval"),
            (b"P6\nx 1\n255\n", "width must be a decimal integer"),
            (b"P6\n1 y\n255\n", "height must be a decimal integer"),
            (b"P6\n1 1\nz\n", "maxval must be a decimal integer"),
            (b"P6\n-1 1\n255\n", "width must be a decimal integer"),
            (b"P6\n0 1\n255\n", "width must be positive; got 0"),
            (b"P6\n1 0\n255\n", "height must be positive; got 0"),
            (b"P6\n1 1\n0\n", "maxval must be positive; got 0"),
        ]
    elif case == "unsupported-maxval":
        cases = [
            (b"P6\n1 1\n254\n\x00\x00\x00", "Unsupported PPM maxval 254"),
            (b"P6\n1 1\n65535\n\x00\x00\x00", "Unsupported PPM maxval 65535"),
        ]
    elif case == "missing-whitespace":
        cases = [
            (
                b"P6\n1 1\n255",
                r"Malformed PPM header: expected whitespace after maxval\.",
            )
        ]
    elif case == "truncated-payload":
        cases = [
            (
                b"P6\n1 1\n255\n\x01\x02",
                r"Truncated PPM payload: expected 3 RGB byte\(s\) for 1x1, got 2\.",
            )
        ]
    else:
        cases = [
            (
                b"P6\n1 1\n255\n\x01\x02\x03\x04",
                r"Extra bytes in PPM payload: expected 3 RGB byte\(s\) for 1x1, got 4\.",
            )
        ]
    for data, message in cases:
        with pytest.raises(error_type, match=message):
            parse_ppm(data)


def test_serialize_ppm_rejects_invalid_buffers_fails() -> None:
    valid = build_image(height=2, width=2, seed=DEFAULT_SEED)
    cases = [
        ([[[10, 20, 30]]], TypeError, r"must be a numpy\.ndarray"),
        (valid[..., 0], ValueError, "must have shape"),
        (valid[..., :2], ValueError, "must have 3 channels"),
        (valid.astype(np.int16), ValueError, "must have dtype uint8"),
    ]
    for image, error_type, message in cases:
        with pytest.raises(error_type, match=message):
            serialize_ppm(cast(np.ndarray, image))


def test_read_and_write_image_reject_unsupported_extensions_fails(tmp_path: Path) -> None:
    image = build_image(height=1, width=1, seed=DEFAULT_SEED)
    for suffix in (".jpg", ".bmp", ".gif", ""):
        path = tmp_path / f"image{suffix}"
        with pytest.raises(ValueError, match="Unsupported image extension"):
            read_image(path)
        with pytest.raises(ValueError, match="Unsupported image extension"):
            write_image(path, image)


def test_image_helpers_wrap_ffmpeg_failures_as_runtime_error_fails(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    for error in (
        subprocess.CalledProcessError(1, ["ffmpeg"]),
        FileNotFoundError("ffmpeg"),
    ):
        source = build_ppm(tmp_path / "source.ppm")
        target = tmp_path / "image.png"
        run_cmd = mocker.patch("jpg_compress.utils.images.run_cmd", side_effect=error)
        with pytest.raises(RuntimeError, match=r"Failed to convert PPM .* to PNG .* with ffmpeg"):
            ppm_to_png(source, target)
        assert run_cmd.call_count == 1
        run_cmd.reset_mock()

        png_path = tmp_path / "input.png"
        png_path.write_bytes(
            b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 2, 1)
        )
        with pytest.raises(RuntimeError, match=r"Failed to convert PNG .* to PPM .* with ffmpeg"):
            read_image(png_path)
        assert run_cmd.call_count == 1


def test_png_conversion_helpers_validate_dimensions_losslessness_and_magic_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = build_image(height=1, width=2, seed=DEFAULT_SEED)
    source = tmp_path / "source.ppm"
    target = tmp_path / "image.png"
    monkeypatch.setattr(images_module, "read_ppm", lambda _path: image)
    monkeypatch.setattr(images_module, "_run_ffmpeg_conversion", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(images_module, "get_png_dimensions", lambda _path: (3, 1))
    with pytest.raises(ValueError, match="PNG conversion dimension mismatch"):
        ppm_to_png(source, target)

    monkeypatch.setattr(images_module, "get_png_dimensions", lambda _path: (2, 1))
    monkeypatch.setattr(images_module, "_convert_png_to_ppm", lambda *_args, **_kwargs: None)
    different = image.copy()
    different[0, 0, 0] = np.uint8(int(different[0, 0, 0]) ^ 0xFF)
    responses = iter((image, different))
    monkeypatch.setattr(images_module, "read_ppm", lambda _path: next(responses))
    with pytest.raises(RuntimeError, match="was not lossless"):
        ppm_to_png(source, target)

    monkeypatch.setattr(images_module, "read_ppm", lambda _path: image)
    ppm_to_png(source, target)

    bad_png = tmp_path / "bad.png"
    bad_png.write_bytes(b"not-a-png")
    with pytest.raises(ValueError, match="nie jest poprawnym plikiem PNG"):
        get_png_dimensions(bad_png)


def test_read_image_png_dispatches_and_rejects_dimension_mismatch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    png_path = tmp_path / "image.png"
    monkeypatch.setattr(images_module, "get_png_dimensions", lambda _path: (3, 2))
    monkeypatch.setattr(images_module, "_convert_png_to_ppm", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(images_module, "read_ppm", lambda _path: image)
    np.testing.assert_array_equal(read_image(png_path), image)

    monkeypatch.setattr(images_module, "get_png_dimensions", lambda _path: (4, 2))
    with pytest.raises(ValueError, match="PNG conversion dimension mismatch"):
        read_image(png_path)
