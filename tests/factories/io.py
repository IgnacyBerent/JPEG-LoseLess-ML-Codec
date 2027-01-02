"""Deterministic temporary PPM and PNG image-file factories."""

import struct
import zlib
from pathlib import Path
from typing import Final

import numpy as np

from tests.factories.helpers import DEFAULT_SEED
from tests.factories.images import build_image

PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
_PNG_CHANNELS: Final = 3
_PNG_BIT_DEPTH: Final = 8
_PNG_COLOR_TYPE_RGB: Final = 2
_PNG_FILTER_NONE: Final = 0
_PNG_FILTER_SUB: Final = 1
_PNG_FILTER_UP: Final = 2
_PNG_FILTER_AVERAGE: Final = 3
_PNG_FILTER_PAETH: Final = 4
_KODAK_IMAGE_COUNT: Final = 24
_BYTE_MASK: Final = 0xFF


def write_ppm(path: Path, image: np.ndarray) -> Path:
    """Write a canonical G -> R -> B uint8 image as binary RGB PPM."""
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise ValueError("PPM factory requires an unsigned byte image.")
    if array.ndim == 2:
        rgb = np.repeat(array[:, :, np.newaxis], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 3:
        rgb = array[:, :, [1, 0, 2]]
    else:
        raise ValueError("PPM factory expects shape (height, width) or (height, width, 3).")

    height, width = rgb.shape[:2]
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + np.ascontiguousarray(rgb).tobytes())
    return path


def build_ppm(
    path: Path,
    *,
    height: int = 3,
    width: int = 4,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Build and write a deterministic PPM file with canonical channel handling."""
    image = build_image(height=height, width=width, seed=seed)
    return write_ppm(path, image)


def build_png_bytes(
    image: np.ndarray,
    *,
    filter_type: int = _PNG_FILTER_NONE,
    bit_depth: int = _PNG_BIT_DEPTH,
    color_type: int = _PNG_COLOR_TYPE_RGB,
    corrupt_crc: bool = False,
) -> bytes:
    """Build deterministic 8-bit RGB PNG bytes with an overridable scanline filter.

    The optional ``bit_depth``/``color_type`` overrides write a header that does
    not match the 8-bit RGB payload so callers can exercise PNG format
    validation. ``corrupt_crc`` flips one IDAT payload byte without updating the
    chunk CRC.
    """
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise ValueError("PNG factory requires an unsigned byte image.")
    if array.ndim == 2:
        rgb = np.repeat(array[:, :, np.newaxis], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 3:
        rgb = array[:, :, [1, 0, 2]]
    else:
        raise ValueError("PNG factory expects shape (height, width) or (height, width, 3).")

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    raw = bytearray()
    previous = bytes(width * _PNG_CHANNELS)
    for row_index in range(height):
        row = np.ascontiguousarray(rgb[row_index]).tobytes()
        filtered = _filter_png_row(row, previous, filter_type=filter_type)
        raw.append(filter_type)
        raw.extend(filtered)
        previous = row

    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    data = bytearray(
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw)))
        + _png_chunk(b"IEND", b"")
    )
    if corrupt_crc:
        idat_position = data.index(b"IDAT")
        data[idat_position + 4] ^= 1
    return bytes(data)


def write_png(
    path: Path,
    image: np.ndarray,
    *,
    filter_type: int = _PNG_FILTER_NONE,
    bit_depth: int = _PNG_BIT_DEPTH,
    color_type: int = _PNG_COLOR_TYPE_RGB,
    corrupt_crc: bool = False,
) -> Path:
    """Write deterministic PNG bytes for ``image`` and return ``path``."""
    data = build_png_bytes(
        image,
        filter_type=filter_type,
        bit_depth=bit_depth,
        color_type=color_type,
        corrupt_crc=corrupt_crc,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def build_kodak_png_dataset(
    dataset_dir: Path,
    *,
    height: int = 3,
    width: int = 4,
    seed: int = DEFAULT_SEED,
    cycle_filters: bool = True,
) -> tuple[tuple[str, np.ndarray], ...]:
    """Write a deterministic 24-file Kodak-shaped synthetic PNG dataset.

    Returns the sorted ``(filename, canonical_image)`` pairs in the same order
    the dataset loader must return.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[str, np.ndarray]] = []
    for index in range(_KODAK_IMAGE_COUNT):
        filename = f"{index + 1:02d}.png"
        image = build_image(height=height, width=width, seed=seed + index)
        filter_type = index % 5 if cycle_filters else _PNG_FILTER_NONE
        write_png(dataset_dir / filename, image, filter_type=filter_type)
        entries.append((filename, image))
    return tuple(entries)


def _filter_png_row(row: bytes, previous: bytes, *, filter_type: int) -> bytes:
    if filter_type == _PNG_FILTER_NONE:
        return row
    if filter_type == _PNG_FILTER_SUB:
        return bytes(
            (value - (row[index - _PNG_CHANNELS] if index >= _PNG_CHANNELS else 0)) & _BYTE_MASK
            for index, value in enumerate(row)
        )
    if filter_type == _PNG_FILTER_UP:
        return bytes((value - previous[index]) & _BYTE_MASK for index, value in enumerate(row))
    if filter_type == _PNG_FILTER_AVERAGE:
        return bytes(
            (
                value
                - (
                    (
                        (row[index - _PNG_CHANNELS] if index >= _PNG_CHANNELS else 0)
                        + previous[index]
                    )
                    >> 1
                )
            )
            & _BYTE_MASK
            for index, value in enumerate(row)
        )
    if filter_type == _PNG_FILTER_PAETH:
        return bytes(
            (
                value
                - _paeth_predictor(
                    row[index - _PNG_CHANNELS] if index >= _PNG_CHANNELS else 0,
                    previous[index],
                    previous[index - _PNG_CHANNELS] if index >= _PNG_CHANNELS else 0,
                )
            )
            & _BYTE_MASK
            for index, value in enumerate(row)
        )
    raise ValueError(f"Unsupported PNG factory filter type: {filter_type}.")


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


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)
