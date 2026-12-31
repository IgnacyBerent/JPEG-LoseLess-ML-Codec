"""Lossless PPM/PNG image I/O and RGB conversion helpers.

Implements the lossless image boundary contract supporting the container and
codec decisions of C-ADR-0001, C-ADR-0002, C-ADR-0003, C-ADR-0004,
C-ADR-0006, E-ADR-0001, E-ADR-0004, P-ADR-0001 and P-ADR-0005. PPM P6 8-bit
RGB files are parsed and written strictly and converted at the I/O boundary to
and from the canonical G -> R -> B buffer order of C-ADR-0002 via the shared
pixel helpers. PNG conversion is delegated to the existing ffmpeg helper and
verified for dimensions and losslessness through temporary PPM files.
"""

import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Final

import numpy as np

from jpg_compress.utils.pixels import (
    DEFAULT_BIT_DEPTH,
    canonical_to_rgb,
    rgb_to_canonical,
)
from jpg_compress.utils.process import run_cmd

_PPM_MAGIC: Final = b"P6"
_PPM_MAXVAL: Final = 255
_PPM_COMMENT: Final = 0x23
_PPM_LF: Final = 0x0A
_PPM_CR: Final = 0x0D
_PPM_WHITESPACE: Final = frozenset({0x09, _PPM_LF, 0x0B, 0x0C, _PPM_CR, 0x20})
_PPM_LINE_ENDINGS: Final = frozenset({_PPM_LF, _PPM_CR})
_PPM_CHANNELS: Final = 3
_PPM_DIGIT_ZERO: Final = 0x30
_PPM_DIGIT_NINE: Final = 0x39


def get_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Read (width, height) from the IHDR chunk of a PNG file."""
    with png_path.open("rb") as f:
        header = f.read(24)
        if header[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{png_path.name} nie jest poprawnym plikiem PNG.")
        return struct.unpack(">II", header[16:24])


def png_to_ppm(png_path: Path, ppm_path: Path) -> None:
    """Convert a PNG image to binary PPM using ffmpeg."""
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(png_path),
            str(ppm_path),
        ]
    )


def parse_ppm(data: bytes) -> np.ndarray:
    """Parse binary PPM P6 8-bit RGB bytes into a canonical G -> R -> B buffer.

    The header accepts whitespace and ``#`` comments between tokens, requires
    magic ``P6``, positive dimensions and maxval ``255``, and requires exactly
    one whitespace byte after maxval before the payload. The payload must have
    exactly ``width * height * 3`` RGB bytes; truncated or extra bytes are
    rejected.

    Args:
        data: Complete PPM file bytes.

    Returns:
        A ``(height, width, 3)`` ``uint8`` canonical G -> R -> B array.

    Raises:
        TypeError: If ``data`` is not bytes.
        ValueError: If the header is malformed, maxval is not 255, or the
            payload has truncated or extra bytes.
    """
    if not isinstance(data, bytes):
        raise TypeError(f"PPM data must be bytes; got {type(data).__name__}.")
    index = 0
    magic, index = _read_ppm_token(data, index, "magic")
    if magic != _PPM_MAGIC:
        raise ValueError(f"Unsupported PPM magic {magic!r}; expected binary PPM P6.")
    width_token, index = _read_ppm_token(data, index, "width")
    height_token, index = _read_ppm_token(data, index, "height")
    maxval_token, index = _read_ppm_token(data, index, "maxval")
    width = _parse_ppm_integer(width_token, "width")
    height = _parse_ppm_integer(height_token, "height")
    maxval = _parse_ppm_integer(maxval_token, "maxval")
    if maxval != _PPM_MAXVAL:
        raise ValueError(f"Unsupported PPM maxval {maxval}; only 8-bit maxval 255 is supported.")
    if index < len(data) and data[index] == _PPM_COMMENT:
        index = _skip_ppm_comment(data, index)
    if index >= len(data) or data[index] not in _PPM_WHITESPACE:
        raise ValueError("Malformed PPM header: expected whitespace after maxval.")
    payload_start = _consume_header_terminator(data, index)
    expected = width * height * _PPM_CHANNELS
    payload_length = len(data) - payload_start
    if payload_length < expected:
        raise ValueError(
            f"Truncated PPM payload: expected {expected} RGB byte(s) for {width}x{height}, "
            f"got {payload_length}."
        )
    if payload_length > expected:
        raise ValueError(
            f"Extra bytes in PPM payload: expected {expected} RGB byte(s) for {width}x{height}, "
            f"got {payload_length}."
        )
    rgb = np.frombuffer(data, dtype=np.uint8, count=expected, offset=payload_start)
    return rgb_to_canonical(
        rgb.reshape((height, width, _PPM_CHANNELS)), bit_depth=DEFAULT_BIT_DEPTH
    )


def serialize_ppm(image: np.ndarray) -> bytes:
    """Serialize a canonical G -> R -> B buffer as canonical binary PPM P6 bytes.

    Args:
        image: ``(height, width, 3)`` canonical ``uint8`` G -> R -> B array.

    Returns:
        Canonical ``P6`` header plus exact RGB payload bytes.

    Raises:
        TypeError: If ``image`` is not a NumPy array.
        ValueError: If the canonical buffer shape, channel count or dtype is
            invalid.
    """
    rgb = canonical_to_rgb(image, bit_depth=DEFAULT_BIT_DEPTH)
    height = int(rgb.shape[0])
    width = int(rgb.shape[1])
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + np.ascontiguousarray(rgb).tobytes()


def read_ppm(ppm_path: Path) -> np.ndarray:
    """Read a binary PPM P6 file into a canonical G -> R -> B buffer."""
    return parse_ppm(ppm_path.read_bytes())


def write_ppm(ppm_path: Path, image: np.ndarray) -> None:
    """Write a canonical G -> R -> B buffer as a canonical PPM P6 file."""
    ppm_path.write_bytes(serialize_ppm(image))


def ppm_to_png(ppm_path: Path, png_path: Path) -> None:
    """Convert a PPM file to PNG with ffmpeg and verify dimensions/losslessness.

    Args:
        ppm_path: Source binary PPM file.
        png_path: Destination PNG file.

    Raises:
        RuntimeError: If ffmpeg is unavailable, fails, or the conversion is not
            lossless.
        ValueError: If the source PPM is invalid or the converted PNG
            dimensions differ from the source.
    """
    source = read_ppm(ppm_path)
    _run_ffmpeg_conversion(ppm_path, png_path, source_description="PPM", target_description="PNG")
    height = int(source.shape[0])
    width = int(source.shape[1])
    png_width, png_height = get_png_dimensions(png_path)
    if (png_width, png_height) != (width, height):
        raise ValueError(
            f"PNG conversion dimension mismatch for {png_path}: expected {width}x{height}, "
            f"got {png_width}x{png_height}."
        )
    with tempfile.TemporaryDirectory() as tmp_dir:
        verification_ppm = Path(tmp_dir) / "verification.ppm"
        _convert_png_to_ppm(png_path, verification_ppm)
        verification = read_ppm(verification_ppm)
    if not np.array_equal(verification, source):
        raise RuntimeError(f"PNG conversion of {ppm_path} to {png_path} was not lossless.")


def read_image(image_path: Path) -> np.ndarray:
    """Read a ``.ppm`` or ``.png`` image into a canonical G -> R -> B buffer.

    Args:
        image_path: Source image path with ``.ppm`` or ``.png`` suffix.

    Returns:
        A ``(height, width, 3)`` ``uint8`` canonical G -> R -> B array.

    Raises:
        ValueError: If the extension is unsupported, PNG/PPM metadata is
            invalid or conversion dimensions disagree.
        RuntimeError: If the external PNG conversion command fails.
    """
    suffix = image_path.suffix.lower()
    if suffix == ".ppm":
        return read_ppm(image_path)
    if suffix == ".png":
        width, height = get_png_dimensions(image_path)
        with tempfile.TemporaryDirectory() as tmp_dir:
            ppm_path = Path(tmp_dir) / "image.ppm"
            _convert_png_to_ppm(image_path, ppm_path)
            image = read_ppm(ppm_path)
        image_height = int(image.shape[0])
        image_width = int(image.shape[1])
        if (image_width, image_height) != (width, height):
            raise ValueError(
                f"PNG conversion dimension mismatch for {image_path}: PNG is {width}x{height}, "
                f"converted PPM is {image_width}x{image_height}."
            )
        return image
    raise ValueError(
        f"Unsupported image extension {image_path.suffix!r} for {image_path}; "
        "supported extensions: .ppm, .png."
    )


def write_image(image_path: Path, image: np.ndarray) -> None:
    """Write a canonical G -> R -> B buffer as a ``.ppm`` or ``.png`` image.

    Args:
        image_path: Destination image path with ``.ppm`` or ``.png`` suffix.
        image: ``(height, width, 3)`` canonical ``uint8`` G -> R -> B array.

    Raises:
        ValueError: If the extension is unsupported or the canonical buffer is
            invalid.
        RuntimeError: If the external PNG conversion command fails or is not
            lossless.
    """
    suffix = image_path.suffix.lower()
    if suffix == ".ppm":
        write_ppm(image_path, image)
        return
    if suffix == ".png":
        ppm_bytes = serialize_ppm(image)
        with tempfile.TemporaryDirectory() as tmp_dir:
            ppm_path = Path(tmp_dir) / "image.ppm"
            ppm_path.write_bytes(ppm_bytes)
            ppm_to_png(ppm_path, image_path)
        return
    raise ValueError(
        f"Unsupported image extension {image_path.suffix!r} for {image_path}; "
        "supported extensions: .ppm, .png."
    )


def _read_ppm_token(data: bytes, index: int, name: str) -> tuple[bytes, int]:
    index = _skip_ppm_separators(data, index)
    if index >= len(data):
        raise ValueError(f"Malformed PPM header: missing {name}.")
    start = index
    while index < len(data) and data[index] not in _PPM_WHITESPACE and data[index] != _PPM_COMMENT:
        index += 1
    if index == start:
        raise ValueError(f"Malformed PPM header: empty {name} token.")
    return data[start:index], index


def _skip_ppm_separators(data: bytes, index: int) -> int:
    length = len(data)
    while index < length:
        byte = data[index]
        if byte in _PPM_WHITESPACE:
            index += 1
        elif byte == _PPM_COMMENT:
            index = _skip_ppm_comment(data, index)
        else:
            break
    return index


def _skip_ppm_comment(data: bytes, index: int) -> int:
    length = len(data)
    while index < length and data[index] not in _PPM_LINE_ENDINGS:
        index += 1
    return index


def _parse_ppm_integer(token: bytes, name: str) -> int:
    if not token or any(byte < _PPM_DIGIT_ZERO or byte > _PPM_DIGIT_NINE for byte in token):
        raise ValueError(f"Malformed PPM header: {name} must be a decimal integer.")
    value = int(token)
    if value <= 0:
        raise ValueError(f"Malformed PPM header: {name} must be positive; got {value}.")
    return value


def _consume_header_terminator(data: bytes, index: int) -> int:
    next_index = index + 1
    if data[index] == _PPM_CR and next_index < len(data) and data[next_index] == _PPM_LF:
        return next_index + 1
    return next_index


def _convert_png_to_ppm(png_path: Path, ppm_path: Path) -> None:
    try:
        png_to_ppm(png_path, ppm_path)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(
            f"Failed to convert PNG {png_path} to PPM {ppm_path} with ffmpeg."
        ) from exc


def _run_ffmpeg_conversion(
    source_path: Path,
    target_path: Path,
    *,
    source_description: str,
    target_description: str,
) -> None:
    try:
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(source_path),
                str(target_path),
            ]
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(
            f"Failed to convert {source_description} {source_path} to "
            f"{target_description} {target_path} with ffmpeg."
        ) from exc
