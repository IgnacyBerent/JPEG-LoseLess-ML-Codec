"""Deterministic image, residual and causal-buffer factories.

Images use the canonical ``(height, width, channels)`` layout with the channel
axis in progressive G -> R -> B order per C-ADR-0002.
"""

from typing import Final

import numpy as np

from jpg_compress.utils.pixels import Cursor
from tests.factories.helpers import DEFAULT_SEED, make_rng

CHANNEL_ORDER: Final = ("G", "R", "B")
CHANNEL_INDEX: Final = {"G": 0, "R": 1, "B": 2}


def build_image(
    height: int = 4,
    width: int = 4,
    *,
    channels: int = 3,
    seed: int = DEFAULT_SEED,
    bit_depth: int = 8,
) -> np.ndarray:
    """Build a deterministic image with G -> R -> B channels on the last axis."""
    if height <= 0 or width <= 0 or channels <= 0:
        raise ValueError("Image dimensions and channel count must be positive.")
    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported factory bit depth: {bit_depth}.")

    max_value = (1 << bit_depth) - 1
    dtype = np.uint8 if bit_depth == 8 else np.uint16
    rng = make_rng(seed)
    samples = rng.integers(
        0,
        max_value + 1,
        size=(height, width, channels),
        dtype=np.int64,
    )
    return samples.astype(dtype)


def build_residual_stream(
    shape: tuple[int, ...] = (16,),
    *,
    seed: int = DEFAULT_SEED,
    low: int = -255,
    high: int = 255,
) -> np.ndarray:
    """Build a deterministic signed residual stream with the requested shape."""
    if low > high:
        raise ValueError("Residual bounds must satisfy low <= high.")

    rng = make_rng(seed)
    samples = rng.integers(low, high + 1, size=shape, dtype=np.int64)
    return samples.astype(np.int32)


def build_causal_buffer(
    height: int,
    width: int,
    *,
    cursor: tuple[int, int, int],
    channels: int = 3,
    seed: int = DEFAULT_SEED,
    sentinel: int = 255,
) -> np.ndarray:
    """Build a buffer with sentinel values in current and future positions.

    ``cursor`` is ``(channel, row, col)`` in channel-major G -> R -> B raster
    order per C-ADR-0002. Positions at or after the cursor in the current
    channel, and every position in later channels, hold ``sentinel``.
    """
    if height <= 0 or width <= 0 or channels <= 0:
        raise ValueError("Buffer dimensions and channel count must be positive.")
    if not 1 <= sentinel <= 255:
        raise ValueError("Sentinel must fit in an unsigned byte and be positive.")

    cursor_channel, cursor_row, cursor_col = cursor
    if not 0 <= cursor_channel < channels:
        raise ValueError("Cursor channel is outside the buffer.")
    if not 0 <= cursor_row < height or not 0 <= cursor_col < width:
        raise ValueError("Cursor position is outside the buffer.")

    rng = make_rng(seed)
    valid = rng.integers(
        0,
        sentinel,
        size=(height, width, channels),
        dtype=np.int64,
    ).astype(np.uint8)
    buffer = np.full((height, width, channels), sentinel, dtype=np.uint8)

    for channel in range(channels):
        for row in range(height):
            for col in range(width):
                is_causal = channel < cursor_channel or (
                    channel == cursor_channel
                    and (row < cursor_row or (row == cursor_row and col < cursor_col))
                )
                if is_causal:
                    buffer[row, col, channel] = valid[row, col, channel]

    return buffer


def build_sample_image(
    height: int,
    width: int,
    *,
    kind: str = "random",
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Build a deterministic sample image with the requested intensity pattern."""
    image = build_image(height=height, width=width, seed=seed)
    if kind == "saturated":
        return np.where(image < 128, 0, 255).astype(np.uint8)
    if kind == "random":
        return image
    raise ValueError(f"Unknown sample image kind: {kind}.")


def mutate_non_causal(buffer: np.ndarray, cursor: Cursor) -> np.ndarray:
    """Return a copy with every non-causal sample XOR-mutated."""
    cursor_channel, cursor_row, cursor_col = cursor
    mutated = buffer.copy()
    for channel in range(buffer.shape[2]):
        for row in range(buffer.shape[0]):
            for col in range(buffer.shape[1]):
                is_causal = channel < cursor_channel or (
                    channel == cursor_channel
                    and (row < cursor_row or (row == cursor_row and col < cursor_col))
                )
                if not is_causal:
                    mutated[row, col, channel] = np.uint8(int(mutated[row, col, channel]) ^ 0xFF)
    return mutated
