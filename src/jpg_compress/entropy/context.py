"""Shared causal context model and optional causal bias correction.

Implements the ``shared_causal`` context model and bias-correction contract of
E-ADR-0004/E-ADR-0001 with C-ADR-0002 causal access and C-ADR-0004 integer
rounding. Contexts read only the four causal neighbors from the shared pixel
helper; bias state is per-image and updates identically in encoder and decoder.
"""

from numbers import Integral
from typing import Final

import numpy as np

from jpg_compress.utils.fixedpoint import round_div
from jpg_compress.utils.pixels import (
    DEFAULT_BIT_DEPTH,
    LEFT,
    NORTH,
    NORTH_EAST,
    NORTH_WEST,
    Cursor,
    SpatialOffset,
    extract_causal_neighborhood,
    extract_causal_plane,
    extract_causal_quad_trusted,
    validate_canonical_buffer,
)

CONTEXT_MODEL_ID: Final = "shared_causal"
CONTEXT_COUNT: Final = 27
GRADIENT_DEAD_ZONE: Final = 2
BIAS_RESCALE_THRESHOLD: Final = 256
DEFAULT_BIAS_CORRECTION: Final = False

CONTEXT_OFFSETS: Final[tuple[SpatialOffset, ...]] = (
    LEFT,
    NORTH,
    NORTH_WEST,
    NORTH_EAST,
)


class ContextModel:
    """Shared causal context model with optional per-context bias correction.

    Context computation is immutable and deterministic; only the optional bias
    correction holds per-image running state, reset with :meth:`reset_bias`.
    Bias methods validate ``context`` as an integer in ``[0, 26]`` and raise
    ``TypeError`` or ``ValueError`` otherwise.
    """

    context_model_id: Final = CONTEXT_MODEL_ID
    context_count: Final = CONTEXT_COUNT

    def __init__(self, *, bias_correction: bool = DEFAULT_BIAS_CORRECTION) -> None:
        """Initialize the context model.

        Args:
            bias_correction: Enable causal running-mean bias correction.

        Raises:
            TypeError: If ``bias_correction`` is not a boolean.
        """
        if not isinstance(bias_correction, bool):
            raise TypeError(
                f"bias_correction must be a boolean; got {type(bias_correction).__name__}."
            )
        self._bias_correction = bias_correction
        self._bias_sums = [0] * CONTEXT_COUNT
        self._bias_counts = [0] * CONTEXT_COUNT

    @property
    def bias_correction_enabled(self) -> bool:
        """Return whether causal bias correction is enabled."""
        return self._bias_correction

    @property
    def bias_enabled(self) -> bool:
        """Alias for :attr:`bias_correction_enabled`."""
        return self._bias_correction

    def context_at(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Compute the context ID in ``[0, 26]`` for one subpixel at ``cursor``."""
        return compute_context(buffer, cursor, bit_depth=bit_depth)

    def context_at_trusted(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Compute a context for a codec-validated buffer, cursor and bit depth."""
        channel, row, col = cursor
        # Midpoint of the unsigned sample range, used for out-of-bounds neighbors.
        fallback = 1 << (bit_depth - 1)
        left, north, north_west, north_east = extract_causal_quad_trusted(
            buffer,
            channel,
            row,
            col,
            fallback=fallback,
        )
        return context_from_neighbors(left, north, north_west, north_east)

    def context_plane(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        """Compute context IDs for one channel plane (matches :meth:`context_at`)."""
        return compute_context_plane(buffer, channel, bit_depth=bit_depth)

    def apply_bias(self, raw_residual: int, context: int) -> int:
        """Apply encoder-side bias correction; unchanged when disabled.

        When enabled returns ``raw_residual - bias_estimate(context)``.

        Raises:
            TypeError: If ``raw_residual`` is not an integer or is a boolean.
        """
        residual = _require_integer(raw_residual, "raw_residual")
        context_value = _validate_context(context)
        if not self._bias_correction:
            return residual
        return residual - self.bias_estimate(context_value)

    def remove_bias(self, adjusted_residual: int, context: int) -> int:
        """Undo decoder-side bias correction; unchanged when disabled.

        When enabled returns ``adjusted_residual + bias_estimate(context)``.

        Raises:
            TypeError: If ``adjusted_residual`` is not an integer or is a
                boolean.
        """
        residual = _require_integer(adjusted_residual, "adjusted_residual")
        context_value = _validate_context(context)
        if not self._bias_correction:
            return residual
        return residual + self.bias_estimate(context_value)

    def update_bias(self, raw_residual: int, context: int) -> None:
        """Update running bias statistics with one true raw residual.

        No-op while bias correction is disabled. Updates and rescaling follow
        E-ADR-0004 so encoder and decoder state stay identical.

        Raises:
            TypeError: If ``raw_residual`` is not an integer or is a boolean.
        """
        residual = _require_integer(raw_residual, "raw_residual")
        context_value = _validate_context(context)
        if not self._bias_correction:
            return
        self._bias_sums[context_value] += residual
        self._bias_counts[context_value] += 1
        if self._bias_counts[context_value] >= BIAS_RESCALE_THRESHOLD:
            # Halve accumulated sum and count to keep the running mean adaptive.
            self._bias_sums[context_value] = round_div(self._bias_sums[context_value], 2)
            self._bias_counts[context_value] = max(1, self._bias_counts[context_value] // 2)

    def reset(self) -> None:
        """Alias for :meth:`reset_bias`."""
        self.reset_bias()

    def bias_estimate(self, context: int) -> int:
        """Return the running residual mean estimate, or 0 while count is zero."""
        context_value = _validate_context(context)
        count = self._bias_counts[context_value]
        if count == 0:
            return 0
        return round_div(self._bias_sums[context_value], count)

    def bias_sum(self, context: int) -> int:
        """Return the accumulated raw residual sum for ``context``."""
        return self._bias_sums[_validate_context(context)]

    def bias_count(self, context: int) -> int:
        """Return the accumulated residual count for ``context``."""
        return self._bias_counts[_validate_context(context)]

    def reset_bias(self) -> None:
        """Clear all per-context bias statistics for a fresh image."""
        self._bias_sums = [0] * CONTEXT_COUNT
        self._bias_counts = [0] * CONTEXT_COUNT


def compute_context(
    buffer: np.ndarray,
    cursor: Cursor,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> int:
    """Compute the shared causal context ID at ``cursor`` from four causal neighbors."""
    left, north, north_west, north_east = extract_causal_neighborhood(
        buffer,
        cursor,
        CONTEXT_OFFSETS,
        bit_depth=bit_depth,
    )
    return context_from_neighbors(left, north, north_west, north_east)


def compute_context_plane(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Compute context IDs for one complete channel plane.

    Matches :func:`compute_context` for every position, including boundaries
    (C-ADR-0002).
    """
    validate_canonical_buffer(buffer, bit_depth=bit_depth)
    neighborhood = extract_causal_plane(
        buffer,
        channel,
        CONTEXT_OFFSETS,
        bit_depth=bit_depth,
    )
    left = neighborhood[..., 0]
    north = neighborhood[..., 1]
    north_west = neighborhood[..., 2]
    north_east = neighborhood[..., 3]
    q1 = _quantize_gradient_plane(north_east - north)
    q2 = _quantize_gradient_plane(north - north_west)
    q3 = _quantize_gradient_plane(north_west - left)
    # Mixed-radix packing of three ternary gradients into 27 context IDs.
    context = (q1 + 1) * 9 + (q2 + 1) * 3 + (q3 + 1)
    return np.asarray(context, dtype=np.int64)


def context_from_neighbors(
    left: int,
    north: int,
    north_west: int,
    north_east: int,
) -> int:
    """Compute the quantized-gradient context ID from the four causal neighbors."""
    d1 = north_east - north
    d2 = north - north_west
    d3 = north_west - left
    q1 = -1 if d1 < -GRADIENT_DEAD_ZONE else (1 if d1 > GRADIENT_DEAD_ZONE else 0)
    q2 = -1 if d2 < -GRADIENT_DEAD_ZONE else (1 if d2 > GRADIENT_DEAD_ZONE else 0)
    q3 = -1 if d3 < -GRADIENT_DEAD_ZONE else (1 if d3 > GRADIENT_DEAD_ZONE else 0)
    # Mixed-radix packing of three ternary gradients into 27 context IDs.
    return (q1 + 1) * 9 + (q2 + 1) * 3 + (q3 + 1)


def quantize_gradient(value: int) -> int:
    """Return -1, 0 or 1 for gradients below, inside or above the dead zone."""
    if value < -GRADIENT_DEAD_ZONE:
        return -1
    if value > GRADIENT_DEAD_ZONE:
        return 1
    return 0


def _quantize_gradient_plane(values: np.ndarray) -> np.ndarray:
    quantized = np.where(
        values < -GRADIENT_DEAD_ZONE,
        -1,
        np.where(values > GRADIENT_DEAD_ZONE, 1, 0),
    )
    return np.asarray(quantized, dtype=np.int64)


def _validate_context(context: object) -> int:
    value = _require_integer(context, "context")
    if not 0 <= value < CONTEXT_COUNT:
        raise ValueError(f"Context ID must be in [0, {CONTEXT_COUNT - 1}]; got {value}.")
    return value


def _require_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
    return int(value)
