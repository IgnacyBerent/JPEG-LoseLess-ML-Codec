"""Canonical pixel buffers, causal traversal and shared neighborhood extraction.

Implements the traversal, channel-order, causality and deterministic fallback
contracts of C-ADR-0002 and the deterministic numeric path of C-ADR-0004, plus
the trusted validated image boundary.

Canonical buffers are ``(height, width, 3)`` NumPy arrays with last axis in
progressive G -> R -> B order (index 0 G, 1 R, 2 B). Rows increase downward and
columns increase rightward. Traversal is channel-major G -> R -> B: each
channel plane is visited in row-major raster order (row 0 left to right, then
row 1, ...) before the next channel starts. A cursor is ``(channel, row, col)``.
A spatial offset ``(dr, dc)`` changes the row by ``dr`` and column by ``dc`` in
pixels; a same-channel read is strictly causal only when it targets an already
reconstructed position (an earlier row, or the left part of the current row),
while a negative channel delta reads a fully reconstructed earlier channel.
Out-of-bounds reads return the fixed fallback ``1 << (bit_depth - 1)`` (128 for
8-bit) without clamping. Public helpers validate canonical buffers, cursors,
channels, bit depths and causal offsets, raising ``TypeError`` or ``ValueError``
on violation. Batch extraction matches streaming extraction via
:func:`extract_causal_neighborhood`.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Final, Self

import numpy as np

CHANNEL_COUNT: Final = 3
CHANNEL_G: Final = 0
CHANNEL_R: Final = 1
CHANNEL_B: Final = 2
CHANNEL_ORDER: Final[tuple[str, str, str]] = ("G", "R", "B")
DEFAULT_BIT_DEPTH: Final = 8
SUPPORTED_BIT_DEPTHS: Final[tuple[int, ...]] = (8,)

type SpatialOffset = tuple[int, int]
type ChannelOffset = tuple[int, int, int]
type CausalOffset = SpatialOffset | ChannelOffset
type Cursor = tuple[int, int, int]

LEFT: Final[SpatialOffset] = (0, -1)
NORTH: Final[SpatialOffset] = (-1, 0)
NORTH_WEST: Final[SpatialOffset] = (-1, -1)
NORTH_EAST: Final[SpatialOffset] = (-1, 1)
TWO_NORTH: Final[SpatialOffset] = (-2, 0)
TWO_LEFT: Final[SpatialOffset] = (0, -2)
STANDARD_OFFSETS: Final[tuple[SpatialOffset, ...]] = (
    LEFT,
    NORTH,
    NORTH_WEST,
    NORTH_EAST,
    TWO_NORTH,
    TWO_LEFT,
)

_RGB_CHANNEL_INDICES: Final[tuple[int, int, int]] = (1, 0, 2)
_CANONICAL_DIMENSIONS: Final = 3
_CURSOR_LENGTH: Final = 3
_SPATIAL_OFFSET_LENGTH: Final = 2
_CHANNEL_OFFSET_LENGTH: Final = 3


@dataclass(frozen=True, slots=True)
class ImageSpec:
    """Validated image dimensions, bit depth and sample-range contract.

    Created once at the public codec boundary from a canonical buffer or from
    validated container dimensions; internal traversal code can reuse the
    precomputed trusted values without re-deriving shape or sample bounds.
    """

    width: int
    height: int
    channels: int = CHANNEL_COUNT
    bit_depth: int = DEFAULT_BIT_DEPTH
    max_sample: int = field(init=False)
    fallback: int = field(init=False)

    def __post_init__(self) -> None:
        # Derived sample bounds for trusted inputs already validated at boundaries.
        object.__setattr__(self, "max_sample", (1 << self.bit_depth) - 1)
        object.__setattr__(self, "fallback", 1 << (self.bit_depth - 1))

    @classmethod
    def from_buffer(
        cls,
        buffer: np.ndarray,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> Self:
        """Validate one canonical buffer and derive its trusted image spec."""
        validate_canonical_buffer(buffer, bit_depth=bit_depth)
        return cls(
            width=int(buffer.shape[1]),
            height=int(buffer.shape[0]),
            bit_depth=bit_depth,
        )

    @classmethod
    def from_dimensions(
        cls,
        height: int,
        width: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> Self:
        """Validate dimensions and bit depth into a trusted image spec."""
        _validate_dimensions(height, width)
        validate_bit_depth(bit_depth)
        return cls(width=width, height=height, bit_depth=bit_depth)

    def allocate_buffer(self) -> np.ndarray:
        """Return a zeroed canonical ``(height, width, 3)`` uint8 buffer."""
        return np.zeros((self.height, self.width, self.channels), dtype=np.uint8)


def extract_causal_quad_trusted(
    buffer: np.ndarray,
    channel: int,
    row: int,
    col: int,
    *,
    fallback: int,
) -> tuple[int, int, int, int]:
    """Read ``(left, north, north_west, north_east)`` from validated inputs.

    Hot-path helper for callers that already validated the canonical buffer,
    cursor and bit depth at the codec boundary.
    """
    width = buffer.shape[1]
    if row > 0 and 0 < col < width - 1:
        return (
            int(buffer[row, col - 1, channel]),
            int(buffer[row - 1, col, channel]),
            int(buffer[row - 1, col - 1, channel]),
            int(buffer[row - 1, col + 1, channel]),
        )
    left = int(buffer[row, col - 1, channel]) if col > 0 else fallback
    north = int(buffer[row - 1, col, channel]) if row > 0 else fallback
    north_west = int(buffer[row - 1, col - 1, channel]) if row > 0 and col > 0 else fallback
    north_east = int(buffer[row - 1, col + 1, channel]) if row > 0 and col + 1 < width else fallback
    return left, north, north_west, north_east


def extract_causal_neighborhood_trusted(
    buffer: np.ndarray,
    channel: int,
    row: int,
    col: int,
    offsets: Sequence[SpatialOffset],
    *,
    fallback: int,
) -> tuple[int, ...]:
    """Read validated spatial neighbors without validation or dispatch."""
    height, width = buffer.shape[0], buffer.shape[1]
    samples: list[int] = []
    for dr, dc in offsets:
        target_row = row + dr
        target_col = col + dc
        if 0 <= target_row < height and 0 <= target_col < width:
            samples.append(int(buffer[target_row, target_col, channel]))
        else:
            samples.append(fallback)
    return tuple(samples)


def extract_causal_sample(
    buffer: np.ndarray,
    cursor: Cursor,
    offset: CausalOffset,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> int:
    """Read one causal neighbor at ``cursor``.

    ``offset`` is a spatial ``(dr, dc)`` pair or a channel-relative
    ``(channel_delta, dr, dc)`` triple; later channels are rejected.
    """
    validate_canonical_buffer(buffer, bit_depth=bit_depth)
    channel, row, col = _validate_cursor(cursor, buffer.shape)
    source_channel, dr, dc = _resolve_offset(offset, channel)
    return _read_sample(buffer, row, col, source_channel, dr, dc, bit_depth)


def extract_causal_neighborhood(
    buffer: np.ndarray,
    cursor: Cursor,
    offsets: Sequence[CausalOffset] = STANDARD_OFFSETS,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> tuple[int, ...]:
    """Read an ordered neighborhood of causal samples at ``cursor``.

    Returns samples in ``offsets`` order with fixed fallback out of bounds.
    """
    validate_canonical_buffer(buffer, bit_depth=bit_depth)
    channel, row, col = _validate_cursor(cursor, buffer.shape)
    resolved = [_resolve_offset(offset, channel) for offset in offsets]
    return tuple(
        _read_sample(buffer, row, col, source_channel, dr, dc, bit_depth)
        for source_channel, dr, dc in resolved
    )


def extract_causal_plane(
    buffer: np.ndarray,
    channel: int,
    offsets: Sequence[CausalOffset] = STANDARD_OFFSETS,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Extract a causal neighborhood for one channel plane.

    Returns an ``int64`` array of shape ``(height, width, len(offsets))`` and
    matches :func:`extract_causal_neighborhood` for every position.
    """
    validate_canonical_buffer(buffer, bit_depth=bit_depth)
    _validate_channel(channel)
    resolved = [_resolve_offset(offset, channel) for offset in offsets]
    height, width = buffer.shape[0], buffer.shape[1]
    fallback = boundary_fallback(bit_depth)
    plane = np.full((height, width, len(resolved)), fallback, dtype=np.int64)
    for index, (source_channel, dr, dc) in enumerate(resolved):
        # Only in-bounds cells are overwritten; the rest keep the fallback value.
        _assign_valid_slice(plane[..., index], buffer[..., source_channel], dr, dc)
    return plane


def canonical_to_rgb(
    canonical: np.ndarray,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Convert a canonical G -> R -> B buffer to a new independent RGB array."""
    validate_canonical_buffer(canonical, bit_depth=bit_depth)
    return np.ascontiguousarray(canonical[..., _RGB_CHANNEL_INDICES])


def rgb_to_canonical(
    rgb: np.ndarray,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Convert an RGB array to a new independent canonical G -> R -> B buffer."""
    validate_bit_depth(bit_depth)
    expected_dtype = _dtype_for_bit_depth(bit_depth)
    _validate_three_channel_array(rgb, expected_dtype, "RGB image")
    return np.ascontiguousarray(rgb[..., _RGB_CHANNEL_INDICES])


def iter_traversal(height: int, width: int) -> Iterator[Cursor]:
    """Yield every cursor in channel-major G -> R -> B raster order."""
    _validate_dimensions(height, width)
    for channel in range(CHANNEL_COUNT):
        for row in range(height):
            for col in range(width):
                yield (channel, row, col)


def iter_channel_traversal(height: int, width: int, channel: int) -> Iterator[Cursor]:
    """Yield cursors for one channel plane in row-major raster order."""
    _validate_dimensions(height, width)
    _validate_channel(channel)
    for row in range(height):
        for col in range(width):
            yield (channel, row, col)


def validate_canonical_buffer(
    buffer: np.ndarray,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Validate shape, channel count and dtype of a canonical G -> R -> B buffer.

    Returns the validated buffer.

    Raises:
        TypeError: If ``buffer`` is not a NumPy array.
        ValueError: If the buffer is not a non-empty ``(H, W, 3)`` array with the
            dtype matching ``bit_depth``.
    """
    validate_bit_depth(bit_depth)
    expected_dtype = _dtype_for_bit_depth(bit_depth)
    _validate_three_channel_array(buffer, expected_dtype, "Canonical pixel buffer")
    return buffer


def boundary_fallback(bit_depth: int = DEFAULT_BIT_DEPTH) -> int:
    """Return the fixed out-of-bounds sample ``1 << (bit_depth - 1)``."""
    validate_bit_depth(bit_depth)
    return 1 << (bit_depth - 1)


def validate_bit_depth(bit_depth: int = DEFAULT_BIT_DEPTH) -> int:
    """Validate and return the supported bit depth (currently 8-bit only)."""
    if bit_depth not in SUPPORTED_BIT_DEPTHS:
        raise ValueError(f"Unsupported bit depth: {bit_depth}; only 8-bit samples are supported.")
    return bit_depth


def _dtype_for_bit_depth(bit_depth: int) -> np.dtype[np.uint8]:
    validate_bit_depth(bit_depth)
    return np.dtype(np.uint8)


def _validate_three_channel_array(
    array: np.ndarray,
    expected_dtype: np.dtype[np.uint8],
    label: str,
) -> None:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{label} must be a numpy.ndarray.")
    if array.ndim != _CANONICAL_DIMENSIONS:
        raise ValueError(
            f"{label} must have shape (height, width, 3); got {array.ndim} dimensions."
        )
    height, width, channels = array.shape
    if height <= 0 or width <= 0:
        raise ValueError(f"{label} dimensions must be positive; got ({height}, {width}).")
    if channels != CHANNEL_COUNT:
        raise ValueError(
            f"{label} must have {CHANNEL_COUNT} channels in G -> R -> B order; got {channels}."
        )
    if array.dtype != expected_dtype:
        raise ValueError(f"{label} must have dtype {expected_dtype}; got {array.dtype}.")


def _validate_dimensions(height: int, width: int) -> None:
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive; got ({height}, {width}).")


def _validate_cursor(cursor: Cursor, shape: tuple[int, ...]) -> Cursor:
    if len(cursor) != _CURSOR_LENGTH:
        raise ValueError(f"Cursor must be (channel, row, col); got {cursor!r}.")
    channel, row, col = cursor
    _validate_channel(channel)
    height, width = shape[0], shape[1]
    if not 0 <= row < height or not 0 <= col < width:
        raise ValueError(f"Cursor position ({row}, {col}) is outside a {height}x{width} image.")
    return channel, row, col


def _validate_channel(channel: int) -> None:
    if not 0 <= channel < CHANNEL_COUNT:
        raise ValueError(f"Channel index must be in [0, {CHANNEL_COUNT}); got {channel}.")


def _resolve_offset(offset: CausalOffset, current_channel: int) -> tuple[int, int, int]:
    components = tuple(offset)
    if len(components) == _SPATIAL_OFFSET_LENGTH:
        channel_delta = 0
        dr, dc = components[0], components[1]
    elif len(components) == _CHANNEL_OFFSET_LENGTH:
        channel_delta, dr, dc = components[0], components[1], components[2]
    else:
        raise ValueError(f"Offset must be (dr, dc) or (channel_delta, dr, dc); got {offset!r}.")

    if channel_delta > 0:
        raise ValueError(
            f"Offset {offset!r} reads a later channel relative to channel {current_channel}."
        )
    # A zero channel delta stays in the current channel and must land on an earlier raster
    # position; a negative delta reads an already reconstructed channel at any offset.
    if channel_delta == 0 and not (dr < 0 or (dr == 0 and dc < 0)):
        raise ValueError(
            f"Offset {offset!r} is not strictly causal for the current channel; "
            "require dr < 0 or dr == 0 and dc < 0."
        )
    source_channel = current_channel + channel_delta
    if source_channel < 0:
        raise ValueError(
            f"Offset {offset!r} reads before the first channel from channel {current_channel}."
        )
    return source_channel, dr, dc


def _read_sample(
    buffer: np.ndarray,
    row: int,
    col: int,
    source_channel: int,
    dr: int,
    dc: int,
    bit_depth: int,
) -> int:
    target_row = row + dr
    target_col = col + dc
    height, width = buffer.shape[0], buffer.shape[1]
    if target_row < 0 or target_row >= height or target_col < 0 or target_col >= width:
        return boundary_fallback(bit_depth)
    return int(buffer[target_row, target_col, source_channel])


def _assign_valid_slice(
    destination: np.ndarray,
    source_plane: np.ndarray,
    dr: int,
    dc: int,
) -> None:
    height, width = source_plane.shape
    # Intersect the shifted source bounds with the destination bounds.
    row_start = max(0, -dr)
    row_stop = min(height, height - dr)
    col_start = max(0, -dc)
    col_stop = min(width, width - dc)
    if row_start >= row_stop or col_start >= col_stop:
        return
    # Copy each in-bounds neighbor from its shifted source slice.
    destination[row_start:row_stop, col_start:col_stop] = source_plane[
        row_start + dr : row_stop + dr,
        col_start + dc : col_stop + dc,
    ]
