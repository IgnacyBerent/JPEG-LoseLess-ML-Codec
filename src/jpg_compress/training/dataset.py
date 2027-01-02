"""Deterministic Kodak dataset loading for in-sample training and evaluation.

Implements the fixed 24-image Kodak dataset contract and canonical G -> R -> B
buffers of C-ADR-0005 and C-ADR-0002, lossless 8-bit RGB PNG extraction with
no colour transforms or quantization, and the training-only boundary of
C-ADR-0004, C-ADR-0006, E-ADR-0004, P-ADR-0001, P-ADR-0002, P-ADR-0005 and
P-ADR-0006. This module is never imported by deployed inference paths.
"""

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from jpg_compress.utils.pixels import DEFAULT_BIT_DEPTH, rgb_to_canonical

KODAK_IMAGE_COUNT: Final = 24
KODAK_FILENAMES: Final[tuple[str, ...]] = tuple(
    f"{index:02d}.png" for index in range(1, KODAK_IMAGE_COUNT + 1)
)

_PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
_PNG_IHDR_LENGTH: Final = 13
_PNG_BIT_DEPTH_8: Final = 8
_PNG_COLOR_TYPE_RGB: Final = 2
_PNG_INTERLACE_NONE: Final = 0
_PNG_CHANNELS: Final = 3
_PNG_FILTER_UP: Final = 2
_PNG_FILTER_AVERAGE: Final = 3
_PNG_FILTER_PAETH: Final = 4


@dataclass(frozen=True, slots=True)
class DatasetImage:
    """One losslessly decoded dataset image in canonical G -> R -> B order.

    Attributes:
        filename: Dataset file name such as ``01.png``.
        image: Validated ``(height, width, 3)`` ``uint8`` canonical buffer.
    """

    filename: str
    image: np.ndarray


def load_kodak_dataset(dataset_dir: Path = Path("dataset")) -> tuple[DatasetImage, ...]:
    """Load exactly the 24 sorted Kodak PNG images into canonical buffers.

    Args:
        dataset_dir: Directory containing exactly ``01.png`` through ``24.png``.

    Returns:
        The 24 images in sorted filename order with canonical G -> R -> B
        ``uint8`` buffers.

    Raises:
        TypeError: If ``dataset_dir`` is not a ``pathlib.Path``.
        ValueError: If the directory is missing, does not contain exactly the
            24 expected files, or any PNG is malformed, not 8-bit RGB, or
            otherwise not losslessly decodable.
    """
    paths = _resolve_kodak_paths(dataset_dir)
    return tuple(load_dataset_image(path) for path in paths)


def load_dataset_image(path: Path) -> DatasetImage:
    """Decode one 8-bit RGB PNG file losslessly into a canonical image.

    The PNG IHDR bit depth, colour type, compression, filter and interlace
    fields are validated, every chunk CRC is checked and raw scanlines are
    unfiltered directly without colour conversion or quantization.

    Raises:
        TypeError: If ``path`` is not a ``pathlib.Path``.
        ValueError: If the file is missing, unreadable or not an 8-bit RGB
            non-interlaced PNG.
    """
    if not isinstance(path, Path):
        raise TypeError(f"path must be a pathlib.Path; got {type(path).__name__}.")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Failed to read dataset image {path}: {exc}.") from exc
    rgb = _decode_png_rgb(data, source=str(path))
    canonical = rgb_to_canonical(rgb, bit_depth=DEFAULT_BIT_DEPTH)
    return DatasetImage(filename=path.name, image=canonical)


def _resolve_kodak_paths(dataset_dir: Path) -> tuple[Path, ...]:
    if not isinstance(dataset_dir, Path):
        raise TypeError(f"dataset_dir must be a pathlib.Path; got {type(dataset_dir).__name__}.")
    if not dataset_dir.is_dir():
        raise ValueError(
            f"Kodak dataset directory does not exist or is not a directory: {dataset_dir}."
        )
    entries = sorted(dataset_dir.iterdir())
    names = tuple(entry.name for entry in entries)
    if names != KODAK_FILENAMES:
        expected = set(KODAK_FILENAMES)
        actual = set(names)
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            "Kodak dataset must contain exactly the 24 files 01.png..24.png; "
            f"found {len(names)} file(s); missing: {missing}; unexpected: {unexpected}."
        )
    return tuple(entries)


def _decode_png_rgb(data: bytes, *, source: str) -> np.ndarray:
    if len(data) < len(_PNG_SIGNATURE) or data[: len(_PNG_SIGNATURE)] != _PNG_SIGNATURE:
        raise ValueError(f"Invalid PNG signature in {source}; expected 8-bit RGB PNG data.")
    position = len(_PNG_SIGNATURE)
    width: int | None = None
    height: int | None = None
    idat_chunks: list[bytes] = []
    saw_iend = False
    while position < len(data):
        if position + 12 > len(data):
            raise ValueError(f"Truncated PNG chunk header in {source}.")
        chunk_length = struct.unpack(">I", data[position : position + 4])[0]
        chunk_type = data[position + 4 : position + 8]
        chunk_start = position + 8
        chunk_end = chunk_start + chunk_length
        if chunk_end + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {chunk_type!r} in {source}.")
        chunk_data = data[chunk_start:chunk_end]
        declared_crc = struct.unpack(">I", data[chunk_end : chunk_end + 4])[0]
        computed_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if declared_crc != computed_crc:
            raise ValueError(f"PNG chunk CRC mismatch for {chunk_type!r} in {source}.")
        position = chunk_end + 4
        if chunk_type == b"IHDR":
            width, height = _parse_ihdr(chunk_data, source=source)
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            saw_iend = True
            break
    if width is None or height is None:
        raise ValueError(f"PNG file {source} is missing a valid IHDR chunk.")
    if not saw_iend:
        raise ValueError(f"PNG file {source} is missing the IEND chunk.")
    if not idat_chunks:
        raise ValueError(f"PNG file {source} is missing IDAT image data.")
    try:
        raw = zlib.decompress(b"".join(idat_chunks))
    except zlib.error as exc:
        raise ValueError(f"Failed to decompress PNG image data in {source}: {exc}.") from exc
    return _unfilter_scanlines(raw, height=height, width=width, source=source)


def _parse_ihdr(chunk_data: bytes, *, source: str) -> tuple[int, int]:
    if len(chunk_data) != _PNG_IHDR_LENGTH:
        raise ValueError(f"Malformed PNG IHDR chunk in {source}.")
    width, height, bit_depth, color_type, compression, png_filter, interlace = struct.unpack(
        ">IIBBBBB", chunk_data
    )
    if width <= 0 or height <= 0:
        raise ValueError(f"PNG dimensions must be positive in {source}; got {width}x{height}.")
    if bit_depth != _PNG_BIT_DEPTH_8 or color_type != _PNG_COLOR_TYPE_RGB:
        raise ValueError(
            f"Dataset PNG {source} must be 8-bit RGB (bit depth 8, colour type 2); "
            f"got bit depth {bit_depth}, colour type {color_type}."
        )
    if compression != 0 or png_filter != 0 or interlace != _PNG_INTERLACE_NONE:
        raise ValueError(
            f"Dataset PNG {source} uses unsupported compression/filter/interlace settings; "
            f"got compression {compression}, filter {png_filter}, interlace {interlace}."
        )
    return width, height


def _unfilter_scanlines(raw: bytes, *, height: int, width: int, source: str) -> np.ndarray:
    stride = width * _PNG_CHANNELS
    expected_length = height * (1 + stride)
    if len(raw) != expected_length:
        raise ValueError(
            f"PNG image data length mismatch in {source}: expected {expected_length} byte(s) "
            f"for {width}x{height}, got {len(raw)}."
        )
    decoded = np.empty((height, width, _PNG_CHANNELS), dtype=np.uint8)
    previous = bytearray(stride)
    offset = 0
    for row in range(height):
        filter_type = raw[offset]
        offset += 1
        scanline = raw[offset : offset + stride]
        offset += stride
        current = _unfilter_row(filter_type, scanline, previous, width=width, source=source)
        decoded[row] = np.frombuffer(current, dtype=np.uint8).reshape(width, _PNG_CHANNELS)
        previous = current
    return decoded


def _unfilter_row(
    filter_type: int,
    scanline: bytes,
    previous: bytearray,
    *,
    width: int,
    source: str,
) -> bytearray:
    if filter_type == 0:
        return bytearray(scanline)
    if filter_type == 1:
        row = np.frombuffer(scanline, dtype=np.uint8).reshape(width, _PNG_CHANNELS)
        cumulative = np.cumsum(row, axis=0, dtype=np.uint32) & 0xFF
        return bytearray(cumulative.astype(np.uint8).tobytes())
    if filter_type == _PNG_FILTER_UP:
        row = (
            np.frombuffer(scanline, dtype=np.uint8).astype(np.uint16)
            + np.frombuffer(previous, dtype=np.uint8)
        ) & 0xFF
        return bytearray(row.astype(np.uint8).tobytes())
    if filter_type == _PNG_FILTER_AVERAGE:
        return _unfilter_average(scanline, previous)
    if filter_type == _PNG_FILTER_PAETH:
        return _unfilter_paeth(scanline, previous)
    raise ValueError(f"Unsupported PNG scanline filter type {filter_type} in {source}.")


def _unfilter_average(scanline: bytes, previous: bytearray) -> bytearray:
    row = bytearray(len(scanline))
    bpp = _PNG_CHANNELS
    for index, value in enumerate(scanline):
        left = row[index - bpp] if index >= bpp else 0
        up = previous[index]
        row[index] = (value + ((left + up) >> 1)) & 0xFF
    return row


def _unfilter_paeth(scanline: bytes, previous: bytearray) -> bytearray:
    row = bytearray(len(scanline))
    bpp = _PNG_CHANNELS
    for index, value in enumerate(scanline):
        left = row[index - bpp] if index >= bpp else 0
        up = previous[index]
        upper_left = previous[index - bpp] if index >= bpp else 0
        predictor = _paeth_predictor(left, up, upper_left)
        row[index] = (value + predictor) & 0xFF
    return row


def _paeth_predictor(left: int, up: int, upper_left: int) -> int:
    estimate = left + up - upper_left
    distance_left = abs(estimate - left)
    distance_up = abs(estimate - up)
    distance_upper_left = abs(estimate - upper_left)
    if distance_left <= distance_up and distance_left <= distance_upper_left:
        return left
    if distance_up <= distance_upper_left:
        return up
    return upper_left


__all__ = [
    "KODAK_FILENAMES",
    "KODAK_IMAGE_COUNT",
    "DatasetImage",
    "load_dataset_image",
    "load_kodak_dataset",
]
